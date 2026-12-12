"""Presentation-only projection of reconciled receipts for the current run."""
from collections import Counter
from dataclasses import dataclass

from scripts.asmr_transcribe_lib.srt_normalization import FALLBACK_WARNING_CODE, WARNING_CODE


DONE = {"success", "transcribed", "copied", "skipped"}
ISSUE_FILTERS = {"issues", "warnings", "unfinished"}
CLEANUP = {"completed": "成功", "partial_failed": "失敗", "deferred_dependencies": "等待依賴",
           "deferred_interrupted": "中斷保留", "disabled": "已停用"}


@dataclass
class Completion:
    tone: str
    title: str
    detail: str
    works: str
    tracks: str
    rows: list[tuple[str, str]]
    filters: dict[str, set[str]]
    targets: dict[str, list[str]]
    notes: dict[str, list[str]]


def summarize(plan, result):
    counts, cleanup, warnings, failures = Counter(), Counter(), Counter(), Counter()
    filters = {key: set() for key in ISSUE_FILTERS}
    targets = {key: [] for key in ISSUE_FILTERS}
    notes = {}
    works = set()
    failed_works = set()
    for track in plan.planned_tracks:
        key, work = track.track_id, track.work_id
        works.add(work)
        record = result.get("tracks", {}).get(key, {})
        status = record.get("status") or "interrupted"
        counts[status] += 1
        if status == "failed":
            failed_works.add(work)
            code = record.get("reason")
            label = {"TRANSLATION_FAILED": "字幕翻譯", "OPENCC_FAILED": "繁體轉換",
                     "ASR_EMPTY_TRANSCRIPT": "轉錄無字幕", "SRT_FORMAT_INVALID": "字幕格式",
                     "SRT_VALIDATION_FAILED": "字幕驗證",
                     "ASR_PROCESS_FAILED": "語音辨識", "ASR_EXECUTION_FAILED": "語音辨識",
                     "SRT_TIMESTAMP_ORDER_INVALID": "字幕時間軸"}.get(code, "其他處理")
            failures[label] += 1
        if status == "not_started" and record.get("reason") == "dependency_failed":
            counts["dependency"] += 1
        flags = set(record.get("warnings") or ()) - {"unverified_legacy"}
        items = []
        if FALLBACK_WARNING_CODE in flags:
            items.append("已使用時間軸容錯修復")
        elif WARNING_CODE in flags:
            items.append("字幕時間軸已修復")
        if "ASR_HIGH_REPETITION" in flags:
            items.append("轉錄內容高度重複")
        if "ASR_STEREO_RESCUED" in flags:
            items.append("已用左右聲道局部重辨識修復字幕")
        if flags - {WARNING_CODE, FALLBACK_WARNING_CODE, "ASR_HIGH_REPETITION", "ASR_STEREO_RESCUED"}:
            items.append("其他字幕警告")
        warnings.update(items)
        state = result.get("intermediate_cleanup", {}).get(key, {}).get("status")
        if state:
            label = CLEANUP.get(state, "待確認")
            cleanup[label] += 1
            if state not in {"completed", "disabled"}:
                items.append("中間檔清理：" + label)
        if items:
            notes[key] = items
        for code, matches in (("warnings", items), ("unfinished", status not in DONE),
                              ("issues", items or status not in DONE)):
            if matches:
                filters[code].add(work)
                targets[code].append(key)

    total = len(plan.planned_tracks)
    done = sum(counts[k] for k in DONE)
    remaining = total - done
    rows = []
    primary = "僅轉錄" if plan.mode == "transcribe_only" else "翻譯"
    rows.append(("字幕處理", f"{primary} {counts['success'] + counts['transcribed']}　複製 {counts['copied']}　略過 {counts['skipped']}"))
    if remaining:
        other = remaining - counts["failed"] - counts["cancelled"] - counts["dependency"]
        parts = [("失敗", counts["failed"]), ("依賴未執行", counts["dependency"]),
                 ("已取消", counts["cancelled"]), ("未執行或未確認", other)]
        rows.append(("尚未完成", "　".join(f"{k} {v}" for k, v in parts if v)))
    if failures:
        rows.append(("失敗原因", "　".join(f"{k} {v}" for k, v in failures.items())))
    if warnings:
        rows.append(("字幕警告", "　".join(f"{k} {v}" for k, v in warnings.items())))
    if plan.mode == "transcribe_only":
        cleanup_text = "不適用（僅轉錄）"
    elif plan.settings.get("keep_intermediate_files"):
        cleanup_text = "已停用（保留中間字幕）"
    else:
        cleanup_text = "　".join(f"{k} {v}" for k, v in cleanup.items()) or "無清理紀錄"
    rows.append(("中間檔清理", cleanup_text))
    outcome = result.get("outcome")
    if not result.get("complete") or outcome not in {"completed", "completed_with_errors", "cancelled"}:
        tone, title, detail = "error", "批次執行異常", "結果未完整核對，請查看執行日誌"
    elif failed_works or outcome == "completed_with_errors":
        tone, title = "error", "批次結束，部分作品處理失敗"
        detail = f'{len(failed_works)} 部作品失敗，共 {counts["failed"]} 條音軌失敗'
    elif outcome == "cancelled":
        tone, title, detail = "stopped", "批次已停止", "已完成的字幕已保留，可稍後繼續處理"
    elif remaining:
        tone, title, detail = "error", "批次執行異常", "尚有音軌未確認完成"
    elif notes or result.get("warnings"):
        tone, title = "warning", "處理完成，請檢查結果"
        detail = (f'{len(filters["warnings"])} 部作品有警告，共涉及 {len(notes)} 條音軌'
                  if notes else "批次核對有警告，請查看執行日誌")
    else:
        tone, title = "success", "全部作品處理完成"
        detail = "全部音軌均已略過，無需處理" if counts["skipped"] == total else "所有音軌均已完成，沒有失敗或警告"
    return Completion(tone, title, detail, f'{len(works) - len(filters["unfinished"])} / {len(works)}',
                      f"{done} / {total}", rows, filters, targets, notes)
