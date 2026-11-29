# 模块调用图（任务一 代码理解核对）

## 识别历史模块调用链（据表5源码核对结果整理）

RecordsView.vue (前端)
  -> GET /api/records/         -> RecordsView.list()      -> record.py:34-35 筛选（mine=1 才按 user 过滤）
  -> GET /api/records/options/ -> record.py options()     -> 筛选选项聚合
  -> GET /api/records/stats/   -> record.py stats()       -> _apply_common_filters 共用筛选条件
  -> DELETE /api/records/clear -> record.py clear()       -> all=true 可绕过筛选（表16 R1 严重问题）

训练任务模块调用链
  TrainingView.vue -> POST /api/training-runs/ -> views/training.py:28-44
    -> TrainingManager.start(run.id) -> ml/trainer.py 后台线程
    -> GET /api/training-runs/{id}/progress/ （只读轻量字段）

模型删除链路
  DELETE /api/models/{id}/ -> models.py:201-214 TrainedModel.delete()
    -> model_store.invalidate() + task_model_cache.invalidate() + unlink(.pt)

## 核对结论
- AI 对 4 条调用链的解释中 2 条准确、2 条不准确（默认用户过滤、device 参数），详见报告表5。
