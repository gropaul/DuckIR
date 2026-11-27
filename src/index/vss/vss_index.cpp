#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/parallel/async_result.hpp"
#include "duckdb/parallel/task_executor.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/storage/table_io_manager.hpp"
#include "pdx/common.hpp"
#include "pdx/utils.hpp"
#include "index/vss/vss_index.hpp"

#include <random>
#include "index/vss/vss_parallel_executor.hpp"

#include "index/vss/vss_module.hpp"

#include "duckdb/planner/operator/logical_get.hpp"

namespace duckdb {

VSSIndex::VSSIndex(const Identifier &name, IndexConstraintType index_constraint_type,
                   const vector<column_t> &column_ids, TableIOManager &table_io_manager,
                   const vector<unique_ptr<Expression>> &unbound_expressions, AttachedDatabase &db,
                   const case_insensitive_map_t<Value> &index_creation_options,
                   const IndexStorageInfo &persistence_info)
    : RGPartitionedIndex(name, TYPE_NAME, index_constraint_type, column_ids, table_io_manager, unbound_expressions, db),
      memory_allocator(BufferAllocator::Get(db.GetDatabase())) {
	if (index_constraint_type != IndexConstraintType::NONE) {
		throw NotImplementedException("DuckIR VSS indexes do not support unique or primary key constraints");
	}

	// We only support one ARRAY column
	D_ASSERT(logical_types.size() == 1);
	const auto &embedding_type = logical_types[0];
	D_ASSERT(embedding_type.id() == LogicalTypeId::ARRAY);

	const auto num_dimensions = ArrayType::GetSize(embedding_type);

	// DuckDB v1.5.6 does not persist the WITH options in its catalog, so a
	// persisted index reads them from its storage info (MakeStorageInfo).
	const auto &options = persistence_info.IsValid() ? persistence_info.options : index_creation_options;

	// Try to get the vector metric from the options, this parameter should be verified during binding.
	auto dist_metric = VSSWrapper::DEFAULT_DISTANCE_METRIC;
	const auto dist_metric_opt = options.find("metric");
	if (dist_metric_opt != options.end()) {
		const auto dist_metric_val = VSSIndex::DISTANCE_METRIC_MAP.find(dist_metric_opt->second.GetValue<string>());
		if (dist_metric_val != VSSIndex::DISTANCE_METRIC_MAP.end()) {
			dist_metric = dist_metric_val->second;
		}
	}

	auto quantization = VSSWrapper::DEFAULT_QUANTIZATION;
	const auto quantization_opt = options.find("quantization");
	if (quantization_opt != options.end()) {
		const auto quantization_val = VSSIndex::QUANTIZATION_MAP.find(quantization_opt->second.GetValue<string>());
		if (quantization_val != VSSIndex::QUANTIZATION_MAP.end()) {
			quantization = quantization_val->second;
		}
	}

	auto n_probe = VSSWrapper::DEFAULT_N_PROBE;
	const auto n_probe_opt = options.find("n_probe");
	if (n_probe_opt != options.end()) {
		n_probe = n_probe_opt->second.GetValue<int32_t>();
	}

	// A persisted index always has its seed: only a new one draws (std::random_device may throw).
	int32_t seed;
	const auto seed_opt = options.find("seed");
	if (seed_opt != options.end()) {
		seed = seed_opt->second.GetValue<int32_t>();
	} else {
		std::random_device random_device;
		seed = std::uniform_int_distribution<int32_t>(VSSWrapper::MIN_SEED, VSSWrapper::MAX_SEED)(random_device);
	}

	auto build_cluster_sketches = VSSWrapper::DEFAULT_CLUSTER_SKETCHES;
	const auto cluster_sketches_opt = options.find("cluster_sketches");
	if (cluster_sketches_opt != options.end()) {
		build_cluster_sketches = cluster_sketches_opt->second.GetValue<bool>();
	}

	Value max_cluster_size_setting;
	db.GetDatabase().TryGetCurrentSetting("duckir_vss_experimental_max_cluster_size", max_cluster_size_setting);
	const auto max_cluster_size = max_cluster_size_setting.IsNull() ? VSSWrapper::DEFAULT_MAX_CLUSTER_SIZE
	                                                                : max_cluster_size_setting.GetValue<uint32_t>();
	Value cluster_sketch_check_setting;
	db.GetDatabase().TryGetCurrentSetting("duckir_vss_cluster_sketch_check", cluster_sketch_check_setting);
	const auto cluster_sketch_check = cluster_sketch_check_setting.IsNull()
	                                      ? PDX::ClusterSketchCheck::WHEN_CLUSTER_NOT_CACHED
	                                      : CLUSTER_SKETCH_CHECK_MAP.at(cluster_sketch_check_setting.ToString());

	Value cluster_paging_setting;
	db.GetDatabase().TryGetCurrentSetting("duckir_vss_cluster_paging", cluster_paging_setting);
	cluster_paging = cluster_paging_setting.IsNull() || cluster_paging_setting.GetValue<bool>();
	Value paging_counters_setting;
	db.GetDatabase().TryGetCurrentSetting("duckir_vss_paging_counters", paging_counters_setting);
	record_paging_counters = !paging_counters_setting.IsNull() && paging_counters_setting.GetValue<bool>();

	auto &block_manager = table_io_manager.GetIndexBlockManager();
	allocator = make_uniq<FixedSizeAllocator>(VSSBlockChain::GetSegmentSize(block_manager), block_manager);
	// A persisted index keeps its rotation. Its row groups are loaded once the wrapper exists. If its storage cannot be
	// opened (bind_error), the wrapper gets no pruner.
	VSSDirectory directory;
	unique_ptr<PDX::ADSamplingPruner> pruner;
	std::optional<PDX::SAQModel> saq_model;
	if (persistence_info.IsValid()) {
		persisted_storage_info = CopyStorageInfo(persistence_info);
		try {
			storage_reader =
			    OpenStorage(persistence_info, static_cast<uint32_t>(num_dimensions), directory, pruner, saq_model);
		} catch (std::exception &ex) {
			bind_error = ErrorData(ex);
			pruner.reset();
			saq_model.reset();
		}
	}

	const idx_t row_group_size = table_io_manager.GetRowGroupSize();
	if (quantization == PDX::Quantization::F32) {
		D_ASSERT(ArrayType::GetChildType(embedding_type).id() == LogicalTypeId::FLOAT);

		vss_wrapper = make_uniq<VSSWrapperF32>(dist_metric, num_dimensions, n_probe, seed, max_cluster_size,
		                                       build_cluster_sketches, cluster_sketch_check, row_group_size,
		                                       std::move(pruner), std::nullopt, memory_allocator);
	} else if (quantization == PDX::Quantization::U8) {
		vss_wrapper = make_uniq<VSSWrapperU8>(dist_metric, num_dimensions, n_probe, seed, max_cluster_size,
		                                      build_cluster_sketches, cluster_sketch_check, row_group_size,
		                                      std::move(pruner), std::nullopt, memory_allocator);
	} else if (quantization == PDX::Quantization::SAQ) {
		vss_wrapper = make_uniq<VSSWrapperSAQ>(dist_metric, num_dimensions, n_probe, seed, max_cluster_size,
		                                       build_cluster_sketches, cluster_sketch_check, row_group_size,
		                                       std::move(pruner), std::move(saq_model), memory_allocator);
	} else {
		throw InternalException("Unsupported quantization: %s", quantization);
	}
	// The pruner, before any row group. A persisted index creates or restores and reserves it as it loads, below.
	if (!persistence_info.IsValid()) {
		vss_wrapper->CreatePruner();
		UpdateReservedMemory(static_cast<int64_t>(GetSelfManagedMemorySizeInBytes()));
	}
	Value cache_tiers_setting;
	db.GetDatabase().TryGetCurrentSetting("duckir_vss_cache_tiers", cache_tiers_setting);
	cache_tiers = cache_tiers_setting.IsNull() || cache_tiers_setting.GetValue<bool>();
	// An index created in this session pages its row groups from their temporary chains.
	if (cluster_paging && !storage_reader) {
		storage_reader = make_uniq<VSSBlockChainReader>(table_io_manager.GetIndexBlockManager(), allocator->GetInfo());
	}
	if (storage_reader) {
		storage_reader->counters.enabled = record_paging_counters;
		storage_reader->cache_tiers = cache_tiers;
	}
	if (persistence_info.IsValid() && !bind_error.HasError()) {
		try {
			vss_wrapper->CreatePruner();
			UpdateReservedMemory(static_cast<int64_t>(GetSelfManagedMemorySizeInBytes()));
			LoadRowGroups(*storage_reader, directory, cluster_paging);
			persisted_row_end = directory.row_groups.empty() ? 0 : directory.row_groups.back().row_end;
			// If first_reused_row_id is among the persisted options, a row id was reused. The reconcile must rebuild
			// the affected row groups from the table. See SerializeToDisk for more details.
			const auto first_reused = persistence_info.options.find("first_reused_row_id");
			if (first_reused != persistence_info.options.end()) {
				first_reused_row_id = first_reused->second.GetValue<row_t>();
				RemoveRowGroupsOverlapping({first_reused_row_id, NumericLimits<row_t>::Maximum()});
			}
			needs_reconciliation = true;
		} catch (std::exception &ex) {
			bind_error = ErrorData(ex);
		}
	}

	function_matcher = MakeFunctionMatcher(*vss_wrapper.get());
}

VSSIndex::~VSSIndex() {
	buffer_manager.FreeReservedMemory(table_scan_reserved_bytes.load());
}

void VSSIndex::ReserveTableScanMetadata(const idx_t num_rows) {
	const idx_t block_size = table_io_manager.GetBlockManagerForRowData().GetBlockSize();
	const idx_t column_bytes = num_rows * vss_wrapper->GetNumDimensions() * sizeof(float);
	const idx_t bytes = (column_bytes + block_size - 1) / block_size * DUCKDB_TABLE_SCAN_METADATA_BYTES_PER_BLOCK;
	buffer_manager.ReserveMemory(bytes);
	table_scan_reserved_bytes += bytes;
}

/******************************************************************
 * Index creation and search methods specific to the parallel implementation
 ******************************************************************/

bool VSSIndex::IsInSyncWithTable(DataTable &table) const {
	return !bind_error.HasError() && !needs_reconciliation && !has_unindexed_rows && !has_staged_deletes &&
	       FindStaleRowGroups(table).empty();
}

unique_ptr<StorageLockKey> VSSIndex::SyncAndLockForSearch(ClientContext &context, DataTable &table) {
	bool in_sync;
	{
		auto _lock = rwlock.GetSharedLock();
		in_sync = IsInSyncWithTable(table);
	}
	if (!in_sync) {
		SyncWithTable(context, table);
	}
	return rwlock.GetSharedLock();
}

optional_idx VSSIndex::LookupRowGroup(const row_t row_id) const {
	return DispatchWrapper([&](auto &wrapper) { return wrapper.LookupRowGroup(row_id); });
}

bool VSSIndex::IsEmptyRowGroup(const idx_t row_group_idx) const {
	return DispatchWrapper([&](auto &wrapper) { return wrapper.IsEmptyRowGroup(row_group_idx); });
}

RowRange VSSIndex::GetRowGroupRange(const idx_t row_group_idx) const {
	return DispatchWrapper([&](auto &wrapper) {
		const auto &row_group = wrapper.GetRowGroup(row_group_idx);
		return RowRange {row_group.row_start, row_group.row_end};
	});
}

void VSSIndex::AppendRows(const idx_t row_group_idx, const row_t *const row_ids, float *const transformed_embeddings,
                          const idx_t count, PDX::ParallelExecutor *const executor) {
	DispatchWrapper([&](auto &wrapper) {
		wrapper.AppendRows(row_group_idx, row_ids, transformed_embeddings, count, storage_reader.get(), buffer_manager,
		                   executor);
	});
}

void VSSIndex::DeleteRow(const row_t row_id) {
	DispatchWrapper([&](auto &wrapper) { wrapper.DeleteRow(row_id); });
}

vector<RowRange> VSSIndex::FindStaleRowGroups(DataTable &table) const {
	const auto physical_row_groups = GetPhysicalRowGroupRanges(table);
	return DispatchWrapper([&](auto &wrapper) { return wrapper.FindStaleRowGroups(physical_row_groups); });
}

void VSSIndex::MarkClosedRowGroups(DataTable &table) {
	const auto is_closed = [&](const row_t row_start) {
		const auto row_group_range = GetPhysicalRowGroupRange(table, row_start);
		return !row_group_range.IsEmpty() && IsClosedRowGroup(table, row_group_range);
	};
	DispatchWrapper([&](auto &wrapper) { wrapper.MarkClosedRowGroups(is_closed); });
}

void VSSIndex::RemoveRowGroupsOverlapping(const RowRange range) {
	DispatchWrapper([&](auto &wrapper) { wrapper.RemoveRowGroupsOverlapping(range); });
}

void VSSIndex::DeleteStaleRowIds(const std::vector<RowRange> &ranges) {
	DispatchWrapper([&](auto &wrapper) {
		for (const auto &range : ranges) {
			wrapper.DeleteStaleRowIds(range.start, range.end);
		}
	});
}

template <bool HAS_SEL>
static idx_t GetOptionalIndex(const SelectionVector &sel, const idx_t idx) {
	return HAS_SEL ? sel.get_index_unsafe(idx) : idx;
}

// Selects the valid, finite rows of `sel` into indexable_sel, up to max_rows. Throws on a non-finite one if asked.
template <bool HAS_SEL>
static idx_t SelectIndexableRows(VSSIndexSinkState &state, Vector &embedding_column, const row_t *scanned_row_ids,
                                 const idx_t num_dimensions, const SelectionVector &sel, const idx_t count) {
	const auto &validity = FlatVector::Validity(embedding_column);
	const bool cannot_have_null = validity.CannotHaveNull();
	const auto scanned_embeddings = FlatVector::GetData<float>(ArrayVector::GetChild(embedding_column));
	idx_t indexable_count = 0;
	optional_idx first_non_finite;
	for (idx_t sel_idx = 0; sel_idx < count && state.count + indexable_count < state.max_rows; sel_idx++) {
		const idx_t i = GetOptionalIndex<HAS_SEL>(sel, sel_idx);
		if (!cannot_have_null && !validity.RowIsValid(i)) {
			continue;
		}
		if (!IsFiniteEmbedding(scanned_embeddings + i * num_dimensions, num_dimensions)) {
			if (!first_non_finite.IsValid()) {
				first_non_finite = i;
			}
			continue;
		}
		state.indexable_sel.set_index(indexable_count++, i);
	}
	if (first_non_finite.IsValid()) {
		switch (state.input.unindexable_row_action) {
		case UnindexableRowAction::SKIP:
			break;
		case UnindexableRowAction::THROW:
			throw InvalidInputException("DuckIR VSS: the embedding of row %lld has NaN, infinite or too large values, "
			                            "which cannot be indexed",
			                            scanned_row_ids[first_non_finite.GetIndex()]);
		default:
			throw NotImplementedException("DuckIR VSS: unknown UnindexableRowAction");
		}
	}
	return indexable_count;
}

// The `count` rows `sel` selects, one after the other. Rows to rotate stay in the chunk (the scan copied its array
// data) if none were dropped, else they are copied into raw_embeddings. Without a rotation they go into the output.
template <bool HAS_SEL>
static float *GatherEmbeddings(VSSIndexSinkState &state, float *const scanned_embeddings, const SelectionVector &sel,
                               const idx_t count, const idx_t num_dimensions, float *const output_embeddings) {
	if (!HAS_SEL && state.rotate) {
		return scanned_embeddings;
	}
	if (state.rotate && !state.raw_embeddings) {
		state.raw_embeddings = make_uniq_array_uninitialized<float>(STANDARD_VECTOR_SIZE * num_dimensions);
	}
	float *const target = state.rotate ? state.raw_embeddings.get() : output_embeddings;
	for (idx_t i = 0; i < count; i++) {
		memcpy(target + i * num_dimensions, scanned_embeddings + GetOptionalIndex<HAS_SEL>(sel, i) * num_dimensions,
		       num_dimensions * sizeof(float));
	}
	return target;
}

template <bool HAS_SEL>
static void GatherRowIds(const row_t *row_ids, const SelectionVector &sel, const idx_t count, row_t *const target) {
	for (idx_t i = 0; i < count; i++) {
		target[i] = row_ids[GetOptionalIndex<HAS_SEL>(sel, i)];
	}
}

template <bool HAS_SEL>
SinkResultType VSSIndex::SinkInternal(VSSIndexSinkState &state, DataChunk &chunk, const idx_t indexable_count) {
	auto &embeddings_v = chunk.data[0];
	D_ASSERT(embeddings_v.GetVectorType() == VectorType::FLAT_VECTOR);
	const auto num_dimensions = GetNumDimensions();
	const auto scanned_embeddings = FlatVector::GetDataMutable<float>(ArrayVector::GetChildMutable(embeddings_v));
	float *const output_embeddings = state.embeddings + state.count * num_dimensions;
	float *const indexable_embeddings = GatherEmbeddings<HAS_SEL>(state, scanned_embeddings, state.indexable_sel,
	                                                              indexable_count, num_dimensions, output_embeddings);

	const auto &row_ids_v = chunk.data[1];
	D_ASSERT(row_ids_v.GetVectorType() == VectorType::FLAT_VECTOR);
	const auto scanned_row_ids = FlatVector::GetData<row_t>(row_ids_v);
	if (state.row_ids) {
		GatherRowIds<HAS_SEL>(scanned_row_ids, state.indexable_sel, indexable_count, state.row_ids.get() + state.count);
	}
	if (state.rotate) {
		vss_wrapper->PreprocessEmbeddings(indexable_embeddings, output_embeddings, indexable_count,
		                                  state.executor.get());
	} else {
		vss_wrapper->NormalizeEmbeddings(indexable_embeddings, indexable_count);
	}
	state.count += indexable_count;
	// FINISHED only for the SAQ sample, which sets max_rows.
	return state.count < state.max_rows ? SinkResultType::NEED_MORE_INPUT : SinkResultType::FINISHED;
}

SinkResultType VSSIndex::Sink(IndexSinkState &sink_state, DataChunk &chunk, const SelectionVector &sel,
                              const idx_t count) {
	D_ASSERT(chunk.ColumnCount() == 2);
	auto &state = sink_state.Cast<VSSIndexSinkState>();
	const auto num_dimensions = GetNumDimensions();
	auto &embedding_column = chunk.data[0];
	embedding_column.Flatten();
	const auto scanned_row_ids = FlatVector::GetData<row_t>(chunk.data[1]);
	const idx_t indexable_count =
	    sel.IsSet() ? SelectIndexableRows<true>(state, embedding_column, scanned_row_ids, num_dimensions, sel, count)
	                : SelectIndexableRows<false>(state, embedding_column, scanned_row_ids, num_dimensions, sel, count);
	if (indexable_count == 0) {
		return SinkResultType::NEED_MORE_INPUT;
	}
	// Without a scan selection and with every row indexable, the rows are read in place.
	if (sel.IsSet() || indexable_count < count) {
		return SinkInternal<true>(state, chunk, indexable_count);
	}
	return SinkInternal<false>(state, chunk, indexable_count);
}

VSSIndexSinkState::VSSIndexSinkState(ClientContext &context, const IndexSinkInput &input, float *const embeddings,
                                     const bool rotate, const idx_t max_rows)
    : IndexSinkState(input), embeddings(embeddings), rotate(rotate),
      executor(make_uniq<DuckDBParallelExecutor>(context, input.num_threads)), max_rows(max_rows) {
}

// One DuckDB row group of row ids at a time
void VSSIndex::ReconcileWithTable(DataTable &table) {
	auto row_ids = make_uniq_array<row_t>(GetLargestRowGroupCount(table));
	const auto stage = [&](const RowRange range) {
		StageUnindexedRange(unindexed_row_ranges, range);
	};
	for (const auto &physical : GetPhysicalRowGroupRanges(table)) {
		if (physical.IsEmpty()) {
			continue;
		}
		const idx_t count = FetchCommittedRowIds(table, physical, row_ids.get());
		ReconcileRowGroup(physical, row_ids.get(), count, stage);
	}
}

void VSSIndex::ReconcileRowGroup(const RowRange range, const row_t *const row_ids, const idx_t count,
                                 const std::function<void(RowRange)> &stage) {
	DispatchWrapper([&](auto &wrapper) { wrapper.ReconcileRowGroup(range, row_ids, count, stage); });
}

void VSSIndex::SyncWithTable(ClientContext &context, DataTable &table) {
	auto _lock = rwlock.GetExclusiveLock();

	// The index failed to load when DuckDB bound it: the queries that use it raise the error. Rethrowing an INTERNAL
	// (or FATAL) error as it is would make DuckDB invalidate the whole database: every later query, on any table, would
	// fail until a restart. It is rethrown as an IO error instead, so that only the queries on this index fail.
	if (bind_error.HasError()) {
		if (bind_error.Type() == ExceptionType::INTERNAL || bind_error.Type() == ExceptionType::FATAL) {
			throw IOException("%s index %s could not be loaded: %s", GetIndexType(), name, bind_error.RawMessage());
		}
		bind_error.Throw();
	}

	const auto num_threads = static_cast<idx_t>(TaskScheduler::GetScheduler(context).NumberOfThreads());

	// Row groups a checkpoint merged or dropped: their mirrors go, and the ones still in the table are rebuilt.
	std::vector<idx_t> rows_returned;
	for (const auto &stale : FindStaleRowGroups(table)) {
		RemoveRowGroupsOverlapping(stale);
		const auto bounds = GetPhysicalRowGroupRange(table, stale.start);
		if (bounds.IsEmpty()) {
			continue;
		}
		try {
			const IndexSinkInput sink_input(bounds, bounds.Size(), num_threads);
			auto sink_state = InitializeIndexSinkState(context, sink_input);
			// As of every commit: a DELETE in flight already removed some of these rows from the index. The rows of an
			// INSERT in flight it brings are in the inbox, whose ids DeleteStaleRowIds evicts later in this sync.
			ScanAndSinkRows(table, {bounds}, *sink_state, rows_returned,
			                /*all_committed=*/true);
			BuildRowGroupIndex(*sink_state, table);
		} catch (...) {
			// A failed rebuild leaves no mirror, and its rows staged: the next sync builds them.
			RemoveRowGroupsOverlapping(bounds);
			StageUnindexedRange(unindexed_row_ranges, bounds);
			has_unindexed_rows = true;
			throw;
		}
	}

	// The first query after the first index bind or CREATE INDEX, or after a change the index could not take (a merge
	// that ran out of memory, a failed Insert or Delete). Taken before the reconcile: a request meanwhile stays set.
	if (needs_reconciliation.exchange(false)) {
		try {
			ReconcileWithTable(table);
		} catch (...) {
			needs_reconciliation = true;
			throw;
		}
	}

	// The commits' inbox. The deletes go first: the rebuilds and the reconcile above read the table as of the last
	// published commit, where a row deleted by a commit in flight is still there, and the new row of a reused row id is
	// in the inbox's ranges.
	{
		std::vector<RowRange> committed_ranges;
		std::vector<row_t> committed_deletes;
		{
			const lock_guard<mutex> staging(commit_staging_lock);
			std::swap(committed_ranges, staged_row_ranges);
			std::swap(committed_deletes, staged_deletes);
			has_staged_deletes = false;
		}
		ApplyStagedDeletes(committed_deletes.data(), committed_deletes.size());
		for (const auto &range : committed_ranges) {
			StageUnindexedRange(unindexed_row_ranges, range);
		}
		// New rows at reused ids replace the stale ones a mirror still holds
		DeleteStaleRowIds(unindexed_row_ranges);
	}

	// Unindexed rows, gathered per DuckDB row group: a row group without a mirror is clustered once from all of its
	// rows. Each range is retired on its own because rows of one commit become visible together.
	std::vector<RowRange> still_unindexed;
	idx_t range_idx = 0;
	while (range_idx < unindexed_row_ranges.size()) {
		const auto bounds = GetPhysicalRowGroupRange(table, unindexed_row_ranges[range_idx].start);
		if (bounds.IsEmpty()) {
			// The rows are not in the table yet: their commit is still in flight.
			still_unindexed.push_back(unindexed_row_ranges[range_idx++]);
			continue;
		}
		idx_t num_unindexed_rows = 0;
		for (idx_t i = range_idx; i < unindexed_row_ranges.size() && unindexed_row_ranges[i].start < bounds.end; i++) {
			const auto &range = unindexed_row_ranges[i];
			num_unindexed_rows += static_cast<idx_t>(MinValue<row_t>(range.end, bounds.end) - range.start);
		}
		auto row_group_idx = LookupRowGroup(bounds.start);
		std::vector<RowRange> row_group_ranges;
		for (idx_t i = range_idx; i < unindexed_row_ranges.size() && unindexed_row_ranges[i].start < bounds.end; i++) {
			row_group_ranges.push_back(
			    {unindexed_row_ranges[i].start, MinValue<row_t>(unindexed_row_ranges[i].end, bounds.end)});
		}
		try {
			const IndexSinkInput sink_input(bounds, num_unindexed_rows, num_threads);
			auto sink_state = InitializeIndexSinkState(context, sink_input);
			// One scan for the row group's ranges, each of them retired on its own
			ScanAndSinkRows(table, row_group_ranges, *sink_state, rows_returned);
			const idx_t count = sink_state->count;
			for (idx_t i = 0; i < row_group_ranges.size(); i++) {
				if (rows_returned[i] == 0) {
					// Not committed yet: a later sync indexes them.
					still_unindexed.push_back(row_group_ranges[i]);
				}
			}
			while (range_idx < unindexed_row_ranges.size() && unindexed_row_ranges[range_idx].start < bounds.end) {
				// A range that continues past this row group goes on in the next one
				if (unindexed_row_ranges[range_idx].end > bounds.end) {
					unindexed_row_ranges[range_idx].start = bounds.end;
					break;
				}
				range_idx++;
			}
			if (count == 0) {
				continue;
			}
			// Every row of this mirror was deleted from our index:
			// we remove the mirror and rebuild it from the new rows
			if (row_group_idx.IsValid() && IsEmptyRowGroup(row_group_idx.GetIndex())) {
				RemoveRowGroupsOverlapping(bounds);
				row_group_idx = optional_idx();
			}
			// The scanned rows are appended to the mirror if it exists. Otherwise, the scanned rows build a new mirror.
			if (row_group_idx.IsValid()) {
				AppendToRowGroupIndex(*sink_state, row_group_idx.GetIndex());
			} else {
				BuildRowGroupIndex(*sink_state, table);
			}
		} catch (...) {
			// The row group's staged rows stay staged: the next sync appends them again (rows already appended are
			// skipped) or builds them. A failed build leaves no mirror. A merge before the append that ran out of
			// memory can have dropped rows of the mirror: the next sync reconciles them back.
			if (!row_group_idx.IsValid()) {
				RemoveRowGroupsOverlapping(bounds);
			} else {
				needs_reconciliation = true;
			}
			for (const auto &range : row_group_ranges) {
				StageUnindexedRange(unindexed_row_ranges, range);
			}
			has_unindexed_rows = true;
			throw;
		}
	}
	unindexed_row_ranges = std::move(still_unindexed);
	{
		const lock_guard<mutex> staging(commit_staging_lock);
		has_unindexed_rows = !unindexed_row_ranges.empty() || !staged_row_ranges.empty();
	}

	// We need to close rowgroups before the temporary chains are written so that they are written without the appends
	// headroom.
	MarkClosedRowGroups(table);

	FinishSync();

	// After a sync, the self-managed size of the index can differ from the reserved memory. Reserving the difference
	// makes the two equal again. A negative difference frees memory that the index no longer uses.
	const auto self_managed_bytes = static_cast<int64_t>(GetSelfManagedMemorySizeInBytes());
	UpdateReservedMemory(self_managed_bytes - static_cast<int64_t>(reserved_memory_bytes.load()));
}

uint64_t VSSIndex::GetSelfManagedMemorySizeInBytes() const {
	return vss_wrapper->GetSelfManagedMemorySizeInBytes();
}

void VSSIndex::FinishSync() {
	// The closed row groups the sync loaded fully go back to temporary chains; the open one stays on the heap.
	if (cluster_paging) {
		WriteTemporaryChains();
	}
}

unique_ptr<IndexSinkState> VSSIndex::InitializeIndexSinkState(ClientContext &context,
                                                              const IndexSinkInput &sink_input) {
	D_ASSERT(sink_input.num_rows <= sink_input.row_group_range.Size());
	// One DuckDB row group of transformed embeddings at a time, in a DuckDB buffer of the rows fetched.
	const auto num_dimensions = GetNumDimensions();
	auto embeddings_buffer =
	    buffer_manager.Allocate(MemoryTag::EXTENSION, sink_input.num_rows * num_dimensions * sizeof(float),
	                            /*can_destroy=*/false);
	auto state = make_uniq<VSSIndexSinkState>(
	    context, sink_input, reinterpret_cast<float *>(embeddings_buffer.GetDataMutable()), /*rotate=*/true);
	state->embeddings_buffer = std::move(embeddings_buffer);
	state->row_ids = make_uniq_array_uninitialized<row_t>(sink_input.num_rows);
	return std::move(state);
}

void VSSIndex::BuildRowGroupIndex(IndexSinkState &sink_state, DataTable &table) {
	const auto &state = sink_state.Cast<VSSIndexSinkState>();
	if (state.count == 0) {
		return;
	}
	const auto &input = state.input;
	SetUpIndexForRowGroup(state.row_ids.get(), state.embeddings, state.count, input.row_group_range,
	                      IsClosedRowGroup(table, input.row_group_range), state.executor.get());
}

void VSSIndex::AppendToRowGroupIndex(IndexSinkState &sink_state, const idx_t row_group_idx) {
	const auto &state = sink_state.Cast<VSSIndexSinkState>();
	if (state.count == 0) {
		return;
	}
	AppendRows(row_group_idx, state.row_ids.get(), state.embeddings, state.count, state.executor.get());
}

void VSSIndex::FitSAQModelForCreate(ClientContext &context, DataTable &table) {
	// No row group can reach MIN_EMBEDDINGS_FOR_CLUSTERING rows: they are all Flat, and the first sync that clusters
	// one fits.
	if (!vss_wrapper->NeedsSAQFit() || table.GetTotalRows() < VSSWrapperSAQ::MIN_EMBEDDINGS_FOR_CLUSTERING) {
		return;
	}
	// The first non-NULL rows of every row group, SAQ_FIT_SAMPLE_SIZE in all.
	const auto physical_row_groups = GetPhysicalRowGroupRanges(table);
	const idx_t rows_per_row_group =
	    (PDX::SAQ_FIT_SAMPLE_SIZE + physical_row_groups.size() - 1) / physical_row_groups.size();
	idx_t max_sampled = 0;
	for (const auto &row_group_range : physical_row_groups) {
		max_sampled += MinValue<idx_t>(row_group_range.Size(), rows_per_row_group);
	}
	const auto num_dimensions = GetNumDimensions();
	auto sample = skmeans::AllocateBuffer<float>(memory_allocator, max_sampled * num_dimensions);
	DuckDBParallelExecutor executor(context,
	                                static_cast<idx_t>(TaskScheduler::GetScheduler(context).NumberOfThreads()));
	idx_t num_sampled = 0;
	std::vector<idx_t> rows_returned;
	for (const auto &row_group_range : physical_row_groups) {
		const IndexSinkInput sink_input(row_group_range, MinValue<idx_t>(row_group_range.Size(), rows_per_row_group),
		                                executor.NumWorkers());
		// The identity rotation of an index not fitted yet leaves the rows as they are.
		VSSIndexSinkState sink_state(context, sink_input, sample.get() + num_sampled * num_dimensions,
		                             /*rotate=*/false, sink_input.num_rows);
		ScanAndSinkRows(table, {row_group_range}, sink_state, rows_returned);
		num_sampled += sink_state.count;
	}
	if (num_sampled == 0) {
		return;
	}
	DispatchWrapper([&](auto &wrapper) { wrapper.FitSAQIfNeeded(sample.get(), num_sampled, &executor); });
}

// Called by CREATE INDEX's threads in parallel: each reserves the self-managed memory its row group grew by. PDX's
// buffers are charged as it allocates them.
void VSSIndex::SetUpIndexForRowGroup(const row_t *const row_ids, float *const vectors, const idx_t num_vectors,
                                     const RowRange row_group_range, const bool is_closed,
                                     PDX::ParallelExecutor *const executor) {
	// Without paging, the row groups stay in memory.
	const auto reader = cluster_paging ? storage_reader.get() : nullptr;
	const int64_t self_managed_growth_bytes = DispatchWrapper([&](auto &wrapper) {
		return wrapper.SetUpIndexForRowGroup(row_ids, vectors, num_vectors, row_group_range, is_closed, executor,
		                                     reader, buffer_manager);
	});
	UpdateReservedMemory(self_managed_growth_bytes);
}

uint64_t VSSIndex::EstimateBuildPeakBytes(const idx_t num_embeddings) const {
	return DispatchWrapper([&](auto &wrapper) { return wrapper.EstimateBuildPeakBytes(num_embeddings); });
}

unique_ptr<PDX::ClusterSketchQueryTable>
VSSIndex::CreateSketchQueryTable(const float *const preprocessed_query_embedding) const {
	const auto check = vss_wrapper->GetClusterSketchCheck();
	// Without paging every cluster is in memory, so WHEN_CLUSTER_NOT_CACHED never checks
	if (!vss_wrapper->BuildsClusterSketches() || check == PDX::ClusterSketchCheck::NEVER ||
	    (check == PDX::ClusterSketchCheck::WHEN_CLUSTER_NOT_CACHED && !cluster_paging)) {
		return nullptr;
	}
	return DispatchWrapper([&](auto &wrapper) { return wrapper.CreateSketchQueryTable(preprocessed_query_embedding); });
}

unique_ptr<PDX::IIterativeSearch>
VSSIndex::BeginSearchForRowGroup(const idx_t row_group_idx, const float *const preprocessed_query, const idx_t limit,
                                 PDX::TopKHeap &top_k_heap, const std::vector<size_t> *const passing_row_ids,
                                 const std::vector<uint32_t> *const clusters_access_order,
                                 const PDX::CentroidRankingQuery *const ranking_query,
                                 const PDX::ClusterSketchQueryTable *const sketch_query_table) {
	return DispatchWrapper([&](auto &wrapper) {
		return wrapper.BeginSearchForRowGroup(row_group_idx, preprocessed_query, limit, top_k_heap, passing_row_ids,
		                                      clusters_access_order, ranking_query, sketch_query_table);
	});
}

std::vector<uint32_t>
VSSIndex::GetClustersAccessOrderForRowGroup(const idx_t row_group_idx, const float *const preprocessed_query,
                                            const PDX::CentroidRankingQuery *const ranking_query) {
	return DispatchWrapper([&](auto &wrapper) {
		return wrapper.GetClustersAccessOrderForRowGroup(row_group_idx, preprocessed_query, ranking_query);
	});
}

/******************************************************************
 * Index maintenance
 ******************************************************************/

ErrorData VSSIndex::Append(IndexLock &lock, DataChunk &entries, Vector &row_ids) {
	// Only the row ids are needed, so the index expressions are not evaluated.
	return Insert(lock, entries, row_ids);
}

// Called by DuckDB at commit with the final row ids, before the rows enter the table's row groups. Which row group
// they land in is not knowable here, so only the ids are recorded; SyncWithTable indexes them once the table knows.
ErrorData VSSIndex::Insert(IndexLock &lock, DataChunk &data, Vector &row_ids) {
	// A commit never waits for a search
	const lock_guard<mutex> staging(commit_staging_lock);

	const idx_t count = data.size();
	if (count == 0) {
		return ErrorData();
	}
	try {
		row_ids.Flatten();
		const auto row_id_data = FlatVector::GetData<row_t>(row_ids);
		const auto stage = [&](const RowRange &staged) {
			StageUnindexedRange(staged_row_ranges, staged);
			// Appends land past the persisted row groups: a row id below persisted_row_end was reused.
			if (staged.start < persisted_row_end) {
				first_reused_row_id = MinValue(first_reused_row_id, staged.start);
			}
		};
		// Determine consecutive ranges of row ids.
		// For example: `1, 2, 3, 5, 6 --> [1, 3] + [5, 6]`
		auto range = RowRange::FromStartAndSize(row_id_data[0], 1);
		for (idx_t i = 1; i < count; i++) {
			if (row_id_data[i] == range.end) {
				range.end++;
				continue;
			}
			stage(range);
			range = RowRange::FromStartAndSize(row_id_data[i], 1);
		}
		stage(range);
		has_unindexed_rows = true;
	} catch (...) {
		// DuckDB turns an exception here into a fatal error: the next sync reconciles with the table instead
		RequireReconciliation();
	}
	return ErrorData();
}

// Called by DuckDB at commit. Row ids that are not in the index (never indexed, or reverted before they were) are
// skipped.
void VSSIndex::Delete(IndexLock &lock, DataChunk &entries, Vector &row_ids) {
	// A commit never waits for a search. Before the first sync after a load or CREATE INDEX, deletes wait for it too:
	// its reconcile reads the table as of the last published commit, where the rows of this commit are still there.
	auto search_lock = rwlock.TryGetExclusiveLock();
	if (search_lock && needs_reconciliation) {
		search_lock.reset();
	}
	const lock_guard<mutex> staging(commit_staging_lock);

	try {
		const idx_t count = entries.size();
		row_ids.Flatten();
		const auto row_id_data = FlatVector::GetData<row_t>(row_ids);
		RemoveUnindexedRows(staged_row_ranges, row_id_data, count);
		staged_deletes.insert(staged_deletes.end(), row_id_data, row_id_data + count);
		if (!search_lock) {
			has_staged_deletes = true;
			return;
		}
		// Holding the lock: this commit's deletes, and those staged meanwhile.
		ApplyStagedDeletes(staged_deletes.data(), staged_deletes.size());
		staged_deletes.clear();
		has_staged_deletes = false;
		has_unindexed_rows = !unindexed_row_ranges.empty() || !staged_row_ranges.empty();
	} catch (...) {
		// DuckDB turns an exception here into a fatal error: the staged deletes wait for the next sync, which also
		// reconciles with the table
		has_staged_deletes = !staged_deletes.empty();
		RequireReconciliation();
	}
}

void VSSIndex::StageUnindexedRange(std::vector<RowRange> &ranges, const RowRange range) {
	// The first staged range that starts after this one.
	auto it = std::upper_bound(ranges.begin(), ranges.end(), range.start,
	                           [](row_t start, const RowRange &staged) { return start < staged.start; });
	if (it != ranges.begin() && std::prev(it)->end > range.start) {
		--it;
		it->end = MaxValue<row_t>(it->end, range.end);
	} else {
		it = ranges.insert(it, range);
	}
	// Absorb the following ranges this one now overlaps.
	auto next = std::next(it);
	while (next != ranges.end() && next->start < it->end) {
		it->end = MaxValue<row_t>(it->end, next->end);
		next = ranges.erase(next);
	}
}

// Deleted rows that were never indexed have nothing left to index: take them out of their staged ranges. Only the
// ranges between the smallest and the largest row id are rebuilt, and spliced back at once.
void VSSIndex::RemoveUnindexedRows(std::vector<RowRange> &ranges, const row_t *const row_ids, const idx_t count) {
	if (ranges.empty() || count == 0) {
		return;
	}
	std::vector<row_t> sorted_ids(row_ids, row_ids + count);
	std::sort(sorted_ids.begin(), sorted_ids.end());
	// The first range that ends after the smallest row id, and the first that starts after the largest one.
	const auto first = std::upper_bound(ranges.begin(), ranges.end(), sorted_ids.front(),
	                                    [](row_t id, const RowRange &range) { return id < range.end; });
	const auto last = std::upper_bound(first, ranges.end(), sorted_ids.back(),
	                                   [](row_t id, const RowRange &range) { return id < range.start; });
	if (first == last) {
		return;
	}
	std::vector<RowRange> rebuilt;
	auto id = sorted_ids.begin();
	for (auto it = first; it != last; ++it) {
		row_t start = it->start;
		for (; id != sorted_ids.end() && *id < it->end; ++id) {
			// Row ids in the gap before the range, or repeated, are skipped
			if (*id < start) {
				continue;
			}
			if (*id > start) {
				rebuilt.push_back({start, *id});
			}
			start = *id + 1;
		}
		if (start < it->end) {
			rebuilt.push_back({start, it->end});
		}
	}
	const auto position = ranges.erase(first, last);
	ranges.insert(position, rebuilt.begin(), rebuilt.end());
}

void VSSIndex::ApplyStagedDeletes(const row_t *const row_ids, const idx_t count) {
	for (idx_t i = 0; i < count; i++) {
		// PDX Delete is idempotent: if the row was never indexed, it is a no-op
		DeleteRow(row_ids[i]);
	}
	RemoveUnindexedRows(unindexed_row_ranges, row_ids, count);
}

// Called by DROP INDEX.
// Dropping the allocator's buffers marks their blocks modified; DuckDB frees them at the next checkpoint.
void VSSIndex::ResetStorage(IndexLock &lock) {
	// DuckDB destroys the index next (it rebuilds only ART indexes in place): first, the queries searching it finish.
	{
		std::unique_lock<std::mutex> pins(search_pins_lock);
		is_retired = true;
		search_pins_released.wait(pins, [&] { return search_pins == 0; });
	}
	auto _lock = rwlock.GetExclusiveLock();

	allocator->Reset();
	directory_chain = VSSBlockChain();
	rotation_chain = VSSBlockChain();
	saq_model_chain = VSSBlockChain();
	ResetPersistedChains();
}

bool VSSIndex::MergeIndexes(IndexLock &state, BoundIndex &other_index) {
	throw NotImplementedException("VSSIndex::MergeIndexes() not implemented");
}

void VSSIndex::Vacuum(IndexLock &state) {
}

void VSSIndex::Verify(IndexLock &state) {
	throw NotImplementedException("VSSIndex::Verify() not implemented");
}

string VSSIndex::ToString(IndexLock &state, bool display_ascii) {
	throw NotImplementedException("VSSIndex::ToString() not implemented");
}

void VSSIndex::VerifyAllocations(IndexLock &state) {
	throw NotImplementedException("VSSIndex::VerifyAllocations() not implemented");
}

// Called in debug builds: at most one empty buffer.
void VSSIndex::VerifyBuffers(IndexLock &state) {
	allocator->VerifyBuffers();
}

idx_t VSSIndex::GetInMemorySize(IndexLock &state) const {
	auto _lock = rwlock.GetSharedLock();

	// The allocator only holds the buffers that were not written to disk yet.
	return vss_wrapper->GetInMemorySizeInBytes() + allocator->GetInMemorySize();
}

unique_ptr<VSSIndexStats> VSSIndex::GetStats(const ClientContext &context) const {
	// A concurrent sync changes the mirrors under the search lock. A query that searches this index holds it already:
	// taking it again would wait for any writer queued behind the query.
	unique_ptr<StorageLockKey> search_lock;
	if (!HasSearchGuard(context, *this)) {
		search_lock = rwlock.GetSharedLock();
	}
	auto result = make_uniq<VSSIndexStats>();

	// Make sure to sync any changes made here to `vss_index_info_function.cpp`.
	result->metric = GetDistanceMetric();
	result->quantization = GetQuantization();
	result->num_dimensions = static_cast<int64_t>(GetNumDimensions());
	result->n_probe = static_cast<int64_t>(vss_wrapper->GetNProbe());
	result->seed = static_cast<int64_t>(vss_wrapper->GetSeed());
	result->is_normalized = IsNormalized();
	result->cluster_sketches = vss_wrapper->BuildsClusterSketches();
	result->approximate_lower_bound_memory_usage_bytes = static_cast<int64_t>(vss_wrapper->GetInMemorySizeInBytes());
	result->table_scan_reserved_bytes = static_cast<int64_t>(table_scan_reserved_bytes.load());
	if (storage_reader) {
		const auto &counters = storage_reader->counters;
		result->cluster_acquires = static_cast<int64_t>(counters.cluster_acquires.load());
		result->cluster_cache_misses = static_cast<int64_t>(counters.cluster_cache_misses.load());
		result->cluster_bytes_fetched = static_cast<int64_t>(counters.cluster_bytes_fetched.load());
		result->cluster_sketch_acquires = static_cast<int64_t>(counters.cluster_sketch_acquires.load());
		result->cluster_sketch_cache_misses = static_cast<int64_t>(counters.cluster_sketch_cache_misses.load());
		result->cluster_sketch_bytes_fetched = static_cast<int64_t>(counters.cluster_sketch_bytes_fetched.load());
		result->blocks_read = static_cast<int64_t>(counters.blocks_read.load());
	}

	return result;
}

VSSIndexPlanInfo VSSIndex::GetPlanInfo(const idx_t oid) const {
	auto _lock = rwlock.GetSharedLock();
	VSSIndexPlanInfo info;
	info.oid = oid;
	info.name = GetIndexName().GetIdentifierName();
	info.num_dimensions = GetNumDimensions();
	info.total_num_clusters = GetTotalNumClusters();
	info.num_row_groups = GetNumRowGroups();
	return info;
}

/******************************************************************
 * Index persistence
 ******************************************************************/

unique_ptr<VSSBlockChainReader> VSSIndex::OpenStorage(const IndexStorageInfo &info, const uint32_t num_dimensions,
                                                      VSSDirectory &directory,
                                                      unique_ptr<PDX::ADSamplingPruner> &pruner,
                                                      std::optional<PDX::SAQModel> &saq_model) {
	const auto version = info.options.find("storage_version");
	if (version == info.options.end() || version->second.GetValue<uint32_t>() != VSS_STORAGE_VERSION) {
		throw SerializationException(
		    "The persisted DuckIR VSS index %s cannot be loaded. The persisted index's storage format version (%s) is "
		    "incompatible with the storage version (%u) supported by this version of the DuckIR extension. Indexes are "
		    "currently not backward compatible. Delete the index (DROP INDEX) and recreate it.",
		    name, (version == info.options.end() ? "unknown" : to_string(version->second.GetValue<uint32_t>())),
		    VSS_STORAGE_VERSION);
	}
	const auto &allocator_info = info.allocator_infos[0];
	if (allocator_info.segment_size != allocator->GetSegmentSize()) {
		throw SerializationException("The DuckIR VSS index \"%s\" has segments of %llu bytes instead of %llu", name,
		                             allocator_info.segment_size, allocator->GetSegmentSize());
	}
	// Registers the persisted blocks without reading them: the next checkpoints keep or free them.
	allocator->Init(allocator_info);

	auto reader = make_uniq<VSSBlockChainReader>(table_io_manager.GetIndexBlockManager(), allocator_info);
	// Only DuckDB's WAL replay of a READ_ONLY database sets transient_block_handles (ReplayIndexData), and the only
	// index data this index writes to the WAL is the empty directory of SerializeToWAL (CREATE INDEX). Those buffers
	// have no block to read: there is nothing to load, and the first sync builds the index from the table.
	if (allocator_info.transient_block_handles) {
		directory.num_dimensions = num_dimensions;
		return reader;
	}
	VSSChainInputStream in(*reader);
	VSSBlockChain root;
	root.head.Set(info.root);
	root.num_bytes = info.options.at("directory_bytes").GetValue<idx_t>();
	reader->Open(root);
	directory = VSSDirectory::Read(in);
	directory_chain = reader->Finish();
	if (directory.num_dimensions != num_dimensions) {
		throw SerializationException("The DuckIR VSS index \"%s\" was persisted with %u dimensions instead of %u. DROP "
		                             "INDEX and create it again.",
		                             name, directory.num_dimensions, num_dimensions);
	}
	// If a row group exists without a rotator, we need to throw an error.
	if (directory.rotation.num_bytes == 0 && !directory.row_groups.empty()) {
		throw SerializationException(
		    "The DuckIR VSS index \"%s\" has row groups but no rotation. DROP INDEX and create it again.", name);
	}
	PrefetchResidentData(*reader, directory);
	reader->counters.enabled = record_paging_counters;
	// A directory written to the WAL has no rotation.
	if (directory.rotation.num_bytes > 0) {
		reader->Open(directory.rotation);
		PDX::StreamReader rotation_reader {in};
		pruner = unique_ptr<PDX::ADSamplingPruner>(PDX::ReadRotation(rotation_reader, memory_allocator).release());
		rotation_chain = reader->Finish();
		if (pruner->num_dimensions != num_dimensions) {
			throw SerializationException("The DuckIR VSS index \"%s\" has a rotation of %u dimensions instead of %u. "
			                             "DROP INDEX and create it again.",
			                             name, pruner->num_dimensions, num_dimensions);
		}
	}
	if (directory.saq_model.num_bytes > 0) {
		reader->Open(directory.saq_model);
		PDX::StreamReader saq_model_reader {in};
		saq_model.emplace();
		saq_model->Load(saq_model_reader);
		saq_model_chain = reader->Finish();
	}
	return reader;
}

// Runs one of the buffer manager's prefetch tasks on a TaskExecutor.
class VSSPrefetchTask : public BaseExecutorTask {
public:
	VSSPrefetchTask(TaskExecutor &executor, unique_ptr<AsyncTask> task_p)
	    : BaseExecutorTask(executor), task(std::move(task_p)) {
	}
	void ExecuteTask() override {
		task->Execute();
	}

private:
	unique_ptr<AsyncTask> task;
};

// DuckDB reads each run of adjacent blocks at once and skips what does not fit in memory, which the load then reads.
void VSSIndex::PrefetchResidentData(VSSBlockChainReader &reader, const VSSDirectory &directory) {
	if (!cluster_paging || !table_io_manager.GetIndexBlockManager().Prefetch()) {
		return;
	}
	vector<shared_ptr<BlockHandle>> handles;
	unordered_set<block_id_t> seen;
	reader.GetBlockHandles(directory.rotation, directory.rotation.num_bytes, handles, seen);
	reader.GetBlockHandles(directory.saq_model, directory.saq_model.num_bytes, handles, seen);
	for (const auto &entry : directory.row_groups) {
		reader.GetBlockHandles(entry.chain, entry.resident_bytes, handles, seen);
	}
	TaskExecutor executor(TaskScheduler::GetScheduler(db.GetDatabase()), TaskSchedulerType::ASYNC);
	for (auto &task : buffer_manager.CreatePrefetchTasks(QueryContext(), handles)) {
		executor.ScheduleTask(make_uniq<VSSPrefetchTask>(executor, std::move(task)));
	}
	executor.WorkOnTasks();
}

// Reserves each row group's self-managed memory as it loads, so DuckDB evicts other data while the index grows. PDX's
// buffers are charged as it allocates them.
void VSSIndex::LoadRowGroups(VSSBlockChainReader &reader, const VSSDirectory &directory, const bool page_clusters) {
	for (const auto &entry : directory.row_groups) {
		const uint64_t self_managed_bytes = DispatchWrapper(
		    [&](auto &wrapper) { return wrapper.LoadRowGroup(reader, entry, buffer_manager, page_clusters); });
		UpdateReservedMemory(static_cast<int64_t>(self_managed_bytes));
	}
}

// IndexStorageInfo cannot be copied. A checkpointed index's info has no WAL buffers.
IndexStorageInfo VSSIndex::CopyStorageInfo(const IndexStorageInfo &info) {
	IndexStorageInfo copy(info.name);
	copy.root = info.root;
	copy.options = info.options;
	copy.allocator_infos = info.allocator_infos;
	copy.root_block_ptr = info.root_block_ptr;
	return copy;
}

void VSSIndex::PersistDirtyRowGroups(const std::function<void(idx_t persisted_bytes)> &write_partial_blocks) {
	const bool merge_ran_out_of_memory = DispatchWrapper([&](auto &wrapper) {
		return wrapper.PersistDirtyRowGroups(*allocator, write_partial_blocks, storage_reader.get(), buffer_manager,
		                                     cluster_paging);
	});
	if (merge_ran_out_of_memory) {
		needs_reconciliation = true;
	}
}

void VSSIndex::WriteTemporaryChains() {
	DispatchWrapper([&](auto &wrapper) { wrapper.WriteTemporaryChains(*storage_reader, buffer_manager); });
}

void VSSIndex::AddRowGroupEntries(VSSDirectory &directory) const {
	DispatchWrapper([&](auto &wrapper) { wrapper.AddRowGroupEntries(directory); });
}

void VSSIndex::ResetPersistedChains() {
	DispatchWrapper([&](auto &wrapper) { wrapper.ResetPersistedChains(); });
}

// Like ART::WritePartialBlocks. Flushing every time keeps a later New() from landing in a buffer whose block is not on
// disk yet. Empty buffers go first: DuckDB asserts that the buffers it serializes are not empty.
void VSSIndex::WritePartialBlocks(QueryContext context) {
	allocator->RemoveEmptyBuffers();
	PartialBlockManager partial_block_manager(context, table_io_manager.GetIndexBlockManager(),
	                                          PartialBlockType::FULL_CHECKPOINT);
	allocator->SerializeBuffers(partial_block_manager);
	partial_block_manager.FlushPartialBlocks();
}

void VSSIndex::WriteDirectory(const VSSDirectory &directory) {
	directory_chain.Free(*allocator);
	VSSBlockChainWriter writer(*allocator);
	VSSChainOutputStream out(writer);
	directory.Write(out);
	directory_chain = writer.Finish();
}

IndexStorageInfo VSSIndex::MakeStorageInfo() const {
	IndexStorageInfo info(name);
	info.root = directory_chain.head.Get();
	info.options.emplace("storage_version", Value::UINTEGER(VSS_STORAGE_VERSION));
	info.options.emplace("directory_bytes", Value::UBIGINT(directory_chain.num_bytes));
	info.options.emplace("metric", Value(GetDistanceMetric()));
	info.options.emplace("quantization", Value(GetQuantization()));
	info.options.emplace("n_probe", Value::INTEGER(static_cast<int32_t>(vss_wrapper->GetNProbe())));
	info.options.emplace("seed", Value::INTEGER(vss_wrapper->GetSeed()));
	info.options.emplace("cluster_sketches", Value::BOOLEAN(vss_wrapper->BuildsClusterSketches()));
	info.allocator_infos.push_back(allocator->GetInfo());
	return info;
}

// Called at every checkpoint, also when nothing changed: only the dirty row groups and the directory are rewritten.
IndexStorageInfo VSSIndex::SerializeToDisk(QueryContext context,
                                           const case_insensitive_map_t<Value> &serialization_options) {
	// Not loaded: the index stays as persisted.
	if (bind_error.HasError()) {
		return CopyStorageInfo(persisted_storage_info);
	}
	// DuckDB holds its checkpoint locks here, which a running search can wait for: a busy index keeps its persisted
	// directory and chains.
	auto _lock = rwlock.TryGetExclusiveLock();
	if (!_lock) {
		// Never checkpointed: it persists the empty directory it wrote to the WAL.
		if (rotation_chain.segments.empty()) {
			VSSDirectory directory;
			directory.num_dimensions = static_cast<uint32_t>(GetNumDimensions());
			WriteDirectory(directory);
		}
		WritePartialBlocks(context);
		auto info = MakeStorageInfo();
		const lock_guard<mutex> staging(commit_staging_lock);
		// The persisted chains still hold rows DuckDB dropped before reusing their ids: the next load drops those row
		// groups.
		if (first_reused_row_id < persisted_row_end) {
			info.options.emplace("first_reused_row_id", Value::BIGINT(first_reused_row_id));
		}
		return info;
	}
	// Reused ids no sync has seen yet: the inbox does not survive a restart, but the stale rows must not be persisted
	{
		const lock_guard<mutex> staging(commit_staging_lock);
		DeleteStaleRowIds(staged_row_ranges);
	}
	idx_t bytes_written_since_sync = 0;
	PersistDirtyRowGroups([&](const idx_t persisted_bytes) {
		WritePartialBlocks(context);
		bytes_written_since_sync += persisted_bytes;
		if (bytes_written_since_sync >= MAX_UNSYNCED_CHECKPOINT_BYTES) {
			table_io_manager.GetIndexBlockManager().FileSync();
			bytes_written_since_sync = 0;
		}
	});
	// A SAQ model that is not persisted yet comes from a fit since the last checkpoint, whose rotation replaced the
	// persisted one: both are written.
	const auto saq_model = vss_wrapper->GetSAQModel();
	const bool write_saq_model = saq_model && saq_model_chain.segments.empty();
	if (write_saq_model) {
		rotation_chain.Free(*allocator);
	}
	// Written once, and again after a SAQ fit.
	if (rotation_chain.segments.empty()) {
		VSSBlockChainWriter writer(*allocator);
		VSSChainOutputStream out(writer);
		PDX::WriteRotation(out, GetPruner());
		rotation_chain = writer.Finish();
	}
	if (write_saq_model) {
		VSSBlockChainWriter writer(*allocator);
		VSSChainOutputStream out(writer);
		saq_model->Save(out);
		saq_model_chain = writer.Finish();
	}

	VSSDirectory directory;
	directory.num_dimensions = static_cast<uint32_t>(GetNumDimensions());
	directory.rotation = rotation_chain;
	directory.saq_model = saq_model_chain;
	AddRowGroupEntries(directory);
	WriteDirectory(directory);
	WritePartialBlocks(context);
	// The checkpoint can have moved live segments to other blocks.
	if (storage_reader) {
		storage_reader->UpdateBlockPointers(allocator->GetInfo());
	}
	// The rewritten row groups were paged again: free what they no longer use. Reserving more could throw, which a
	// checkpoint must not: the next sync reserves any growth.
	const auto self_managed_bytes = static_cast<int64_t>(GetSelfManagedMemorySizeInBytes());
	const auto reserved = static_cast<int64_t>(reserved_memory_bytes.load());
	if (self_managed_bytes < reserved) {
		UpdateReservedMemory(self_managed_bytes - reserved);
	}
	// The chains just persisted hold no row whose id was reused.
	{
		const lock_guard<mutex> staging(commit_staging_lock);
		persisted_row_end = directory.row_groups.empty() ? 0 : directory.row_groups.back().row_end;
		first_reused_row_id = NumericLimits<row_t>::Maximum();
	}
	return MakeStorageInfo();
}

// Called when CREATE INDEX commits. The WAL only gets an empty directory and the options: if the process stops before
// the next checkpoint, replay binds an empty index and its first sync indexes the table. Logging the whole index would
// keep it in memory twice until that checkpoint (2x the index size).
IndexStorageInfo VSSIndex::SerializeToWAL(const case_insensitive_map_t<Value> &serialization_options) {
	auto _lock = rwlock.GetExclusiveLock();

	VSSDirectory directory;
	directory.num_dimensions = static_cast<uint32_t>(GetNumDimensions());
	WriteDirectory(directory);
	// Sets the buffers' allocation sizes, which GetInfo reads.
	auto buffers = allocator->InitSerializationToWAL();
	auto info = MakeStorageInfo();
	info.buffers.push_back(std::move(buffers));
	return info;
}

/******************************************************************
 * Misc.
 ******************************************************************/

bool VSSIndex::TryMatchDistanceFunction(const unique_ptr<Expression> &expr,
                                        vector<reference<Expression>> &bindings) const {
	return function_matcher->Match(*expr, bindings);
}

static void TryBindIndexExpressionInternal(Expression &expr, TableIndex table_idx,
                                           const vector<column_t> &index_columns,
                                           const vector<ColumnIndex> &table_columns, bool &success, bool &found) {
	if (expr.GetExpressionType() == ExpressionType::BOUND_COLUMN_REF) {
		found = true;
		auto &ref = expr.Cast<BoundColumnRefExpression>();

		// Rewrite the column reference to fit in the current set of bound column ids
		ref.BindingMutable().table_index = table_idx;

		const auto referenced_column = index_columns[ref.Binding().column_index];
		for (idx_t i = 0; i < table_columns.size(); i++) {
			if (table_columns[i].GetPrimaryIndex() == referenced_column) {
				ref.BindingMutable().column_index = ProjectionIndex(i);
				return;
			}
		}
		success = false;
	}

	ExpressionIterator::EnumerateChildren(expr, [&](Expression &child) {
		TryBindIndexExpressionInternal(child, table_idx, index_columns, table_columns, success, found);
	});
}

bool VSSIndex::TryBindIndexExpression(LogicalGet &get, unique_ptr<Expression> &result) const {
	auto expr_ptr = unbound_expressions.back()->Copy();

	auto &expr = *expr_ptr;
	auto &index_columns = GetColumnIds();
	auto &table_columns = get.GetColumnIds();

	auto success = true;
	auto found = false;

	TryBindIndexExpressionInternal(expr, get.table_index, index_columns, table_columns, success, found);

	if (success && found) {
		result = std::move(expr_ptr);
		return true;
	}
	return false;
}

string VSSIndex::GetQuantization() const {
	switch (vss_wrapper->GetQuantization()) {
	case PDX::Quantization::F32:
		return "f32";
	case PDX::Quantization::U8:
		return "u8";
	case PDX::Quantization::SAQ:
		return "u4";
	default:
		throw InternalException("Unknown quantization");
	}
}

const case_insensitive_map_t<PDX::Quantization> VSSIndex::QUANTIZATION_MAP = {
    {"f32", PDX::Quantization::F32},
    {"u8", PDX::Quantization::U8},
    {"u4", PDX::Quantization::SAQ},
};

const case_insensitive_map_t<PDX::ClusterSketchCheck> VSSIndex::CLUSTER_SKETCH_CHECK_MAP = {
    {"never", PDX::ClusterSketchCheck::NEVER},
    {"when_cluster_not_cached", PDX::ClusterSketchCheck::WHEN_CLUSTER_NOT_CACHED},
};

string VSSIndex::GetDistanceMetric() const {
	switch (vss_wrapper->GetDistanceMetric()) {
	case PDX::DistanceMetric::L2SQ:
		return "l2sq";
	case PDX::DistanceMetric::COSINE:
		return "cosine";
	// case PDX::DistanceMetric::IP:
	// 	return "ip";
	default:
		throw InternalException("Unknown distance metric");
	}
}

const case_insensitive_map_t<PDX::DistanceMetric> VSSIndex::DISTANCE_METRIC_MAP = {
    {"l2sq", PDX::DistanceMetric::L2SQ}, {"cosine", PDX::DistanceMetric::COSINE},
    // {"ip", PDX::DistanceMetric::IP},
};

unique_ptr<ExpressionMatcher> VSSIndex::MakeFunctionMatcher(const VSSWrapper &vss_wrapper) {
	identifier_set_t distance_functions;

	switch (vss_wrapper.GetDistanceMetric()) {
	case PDX::DistanceMetric::L2SQ:
		distance_functions = {"array_distance", "<->"};
		break;
	case PDX::DistanceMetric::COSINE:
		distance_functions = {"array_cosine_distance", "<=>"};
		break;
	// case PDX::DistanceMetric::IP:
	// 	distance_functions = {"array_negative_inner_product", "<#>"};
	//  break;
	default:
		throw NotImplementedException("Unknown distance metric");
	}

	auto matcher = make_uniq<FunctionExpressionMatcher>();
	matcher->function = make_uniq<ManyFunctionMatcher>(distance_functions);
	matcher->expr_type = make_uniq<SpecificExpressionTypeMatcher>(ExpressionType::BOUND_FUNCTION);
	matcher->policy = SetMatcher::Policy::UNORDERED;

	auto array_type = LogicalType::ARRAY(LogicalType::FLOAT, vss_wrapper.GetNumDimensions());

	auto lhs_matcher = make_uniq<ExpressionMatcher>();
	lhs_matcher->type = make_uniq<SetTypesMatcher>(vector<LogicalType>({array_type, LogicalType::BLOB}));
	matcher->matchers.push_back(std::move(lhs_matcher));

	auto rhs_matcher = make_uniq<ExpressionMatcher>();
	rhs_matcher->type = make_uniq<SetTypesMatcher>(vector<LogicalType>({array_type, LogicalType::BLOB}));
	matcher->matchers.push_back(std::move(rhs_matcher));

	return std::move(matcher);
}

string ColumnNamesToString(const TableCatalogEntry &table, const vector<ColumnIndex> &column_ids) {
	string result;
	for (auto &column_id : column_ids) {
		if (!result.empty()) {
			result += "\n";
		}
		if (column_id.IsRowIdColumn()) {
			result += "rowid";
		} else {
			result += table.GetColumn(LogicalIndex(column_id.GetPrimaryIndex())).Name();
		}
	}
	return result;
}

void VSSModule::RegisterIndex(DatabaseInstance &db) {
	IndexType index_type;

	index_type.name = VSSIndex::TYPE_NAME;
	index_type.create_instance = [](CreateIndexInput &input) -> unique_ptr<BoundIndex> {
		auto res = make_uniq<VSSIndex>(input.name, input.constraint_type, input.column_ids, input.table_io_manager,
		                               input.unbound_expressions, input.db, input.options, input.storage_info);
		return std::move(res);
	};
	index_type.create_plan = VSSIndex::CreatePlan;

	db.config.AddExtensionOption("duckir_vss_n_probe",
	                             "override the n_probe parameter when scanning DuckIR VSS indexes (default: " +
	                                 to_string(VSSWrapper::DEFAULT_N_PROBE) + ", must be >= 0)",
	                             LogicalType::INTEGER, Value());
	db.config.AddExtensionOption("duckir_vss_rank_clusters_across_row_groups",
	                             "LATERAL index joins probe clusters nearest to the "
	                             "query across all row groups (default: true); false probes the n_probe nearest of "
	                             "each row group",
	                             LogicalType::BOOLEAN, Value::BOOLEAN(true));
	db.config.AddExtensionOption(
	    "duckir_vss_bruteforce_rows_per_cluster",
	    "filtered LATERAL index joins search the passing rows by brute force, without the index, when they number "
	    "at most this many per cluster of the row groups they are in, and at most duckir_vss_bruteforce_max_rows "
	    "(default: 2, 0 disables it)",
	    LogicalType::DOUBLE, Value::DOUBLE(2.0));
	db.config.AddExtensionOption("duckir_vss_bruteforce_max_rows",
	                             "the most passing rows a filtered LATERAL index join searches by brute force "
	                             "(default: 100000, 0 disables it)",
	                             LogicalType::UBIGINT, Value::UBIGINT(100000));
	db.config.AddExtensionOption(
	    "duckir_vss_experimental_on_the_fly_indexing",
	    "filtered LATERAL index joins whose passing rows are too many for a brute-force search build indexes over only "
	    "the passing rows and search them instead of the row groups: 'always', 'never' or 'auto' (when there are at "
	    "most duckir_vss_on_the_fly_indexing_threshold passing rows per query, queries as estimated; default: never)",
	    LogicalType::VARCHAR, Value("never"), [](ClientContext &, SetScope, Value &parameter) {
		    const auto mode = StringUtil::Lower(parameter.ToString());
		    if (mode != "always" && mode != "never" && mode != "auto") {
			    throw InvalidInputException(
			        "duckir_vss_experimental_on_the_fly_indexing must be 'always', 'never' or 'auto', not '%s'",
			        parameter.ToString());
		    }
		    parameter = Value(mode);
	    });
	db.config.AddExtensionOption(
	    "duckir_vss_on_the_fly_indexing_threshold",
	    "with duckir_vss_experimental_on_the_fly_indexing = 'auto', the indexes over the passing rows are built when "
	    "there are at most this many passing rows per query, queries as estimated (default: 20)",
	    LogicalType::UBIGINT, Value::UBIGINT(20));
	db.config.AddExtensionOption("duckir_vss_on_the_fly_indexing_max_row_groups",
	                             "the most consecutive row groups whose passing rows go into one index built on the "
	                             "fly (default: 0, no limit: the memory left decides)",
	                             LogicalType::UBIGINT, Value::UBIGINT(0));
	db.config.AddExtensionOption("duckir_vss_cluster_paging",
	                             "indexes loaded from a database file read their clusters from it as searches need "
	                             "them, so they can be larger than memory_limit; false loads them fully when they "
	                             "load (default: true)",
	                             LogicalType::BOOLEAN, Value::BOOLEAN(true), nullptr, SetScope::GLOBAL);
	db.config.AddExtensionOption("duckir_vss_paging_counters",
	                             "indexes loaded with it on count their cluster cache's acquires, misses and bytes "
	                             "read, of the clusters and of their sketches, and the blocks read, in "
	                             "duckir_vss_index_info (default: false)",
	                             LogicalType::BOOLEAN, Value::BOOLEAN(false), nullptr, SetScope::GLOBAL);
	db.config.AddExtensionOption("duckir_vss_cache_tiers",
	                             "in indexes loaded with it on, the clusters searches read most often are the last "
	                             "DuckDB evicts from memory (default: true)",
	                             LogicalType::BOOLEAN, Value::BOOLEAN(true), nullptr, SetScope::GLOBAL);
	db.config.AddExtensionOption(
	    "duckir_vss_cluster_sketch_check",
	    "when searches of indexes loaded with it check a cluster's sketch before probing it: 'never' or "
	    "'when_cluster_not_cached', when the cluster must be read from disk (default: when_cluster_not_cached)",
	    LogicalType::VARCHAR, Value("when_cluster_not_cached"),
	    [](ClientContext &, SetScope, Value &parameter) {
		    const auto policy = StringUtil::Lower(parameter.ToString());
		    if (VSSIndex::CLUSTER_SKETCH_CHECK_MAP.find(policy) == VSSIndex::CLUSTER_SKETCH_CHECK_MAP.end()) {
			    throw InvalidInputException("duckir_vss_cluster_sketch_check must be 'never' or "
			                                "'when_cluster_not_cached', not '%s'",
			                                parameter.ToString());
		    }
		    parameter = Value(policy);
	    },
	    SetScope::GLOBAL);
	db.config.AddExtensionOption(
	    "duckir_vss_experimental_max_cluster_size",
	    "incremental maintenance splits clusters when they reach this size, between 32 and 2048 (default: 384)",
	    LogicalType::UBIGINT, Value::UBIGINT(VSSWrapper::DEFAULT_MAX_CLUSTER_SIZE),
	    [](ClientContext &, SetScope, Value &parameter) {
		    const auto max_cluster_size = parameter.GetValue<uint64_t>();
		    if (max_cluster_size < PDX::MAX_CLUSTER_SIZE_LOWER_BOUND ||
		        max_cluster_size > VSSWrapper::MAX_CLUSTER_SIZE_UPPER_BOUND) {
			    throw InvalidInputException(
			        "duckir_vss_experimental_max_cluster_size must be between %d and %d, not %d",
			        PDX::MAX_CLUSTER_SIZE_LOWER_BOUND, VSSWrapper::MAX_CLUSTER_SIZE_UPPER_BOUND, max_cluster_size);
		    }
	    },
	    SetScope::GLOBAL);

	// Register the index type
	db.config.GetIndexTypes().RegisterIndexType(index_type);
}

} // namespace duckdb
