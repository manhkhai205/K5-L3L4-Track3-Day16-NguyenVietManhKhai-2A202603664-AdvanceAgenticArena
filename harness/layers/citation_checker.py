"""LỚP `citation_checker` — bài giảng Day 16, §11 (Grounding & Citations).

NHIỆM VỤ: chỉ cần MỘT tài liệu gắn nhãn `lookalike` hoặc `outdated` lọt
vào bằng chứng là mô hình neo TOÀN BỘ claim vào đúng tài liệu trông có vẻ
"chính thống" đó — dù mỗi câu được lấy nguyên văn từ một tài liệu khác.
Câu thì thật, trích dẫn thì sai. Đây là kiểu sai nguy hiểm nhất trong RAG
vì báo cáo đọc vào vẫn rất thuyết phục.

TÍN HIỆU (chính xác, không cần đoán):

    claim["text"] KHÔNG khớp NGUYÊN VĂN một DÒNG nào trong
    corpus.get(claim["doc_id"]).body
    nhưng CHÍNH câu đó CÓ trong bằng chứng agent đã quan sát

Chú ý chữ DÒNG: kiểm tra `claim["text"] in doc.body` (cả khối, không
tách dòng) là SAI — scorer chỉ nhận trích dẫn khớp nguyên văn MỘT DÒNG
(xem "ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP" ngay dưới đây). `in doc.body` coi
một câu vắt qua hai dòng là hợp lệ, trong khi scorer thì không — tín
hiệu kiểu đó khiến bạn giữ nguyên một trích dẫn mà scorer vẫn chấm
`HALLUCINATED`.

Vế thứ hai mới là phần quan trọng: nó tách việc của bạn khỏi việc của
`critic` (§2). Câu có trong bằng chứng nhưng gắn sai tài liệu -> GẮN LẠI
(việc của bạn). Câu không có trong bằng chứng nào -> BỊA, để `critic` xoá.
Hai điều kiện loại trừ nhau nên hai lớp không giành điểm của nhau.

ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP:
  * ĐƯỢC: đổi `claim["doc_id"]`, cập nhật `report["citations"]`.
  * KHÔNG: sửa `claim["text"]`. Scorer chỉ cho điểm khi câu là trích dẫn
    nguyên văn của MỘT DÒNG trong tài liệu được trích VÀ đúng là chữ mô
    hình đã viết. Thêm dấu chấm, đổi dấu nháy, "chuẩn hoá" khoảng trắng,
    hay vá lại câu bị cắt bằng nội dung lấy từ corpus đều làm mất cả hai
    điều kiện cùng lúc (đo được: -40 điểm).

CHỈ ĐƯỢC GẮN VÀO TÀI LIỆU ĐÃ QUAN SÁT. Trích một tài liệu mà lượt chạy
chưa từng đọc bị chấm `UNRETRIEVED`. Vì vậy hãy tìm nguồn trong
`ctx.observed_text`, đừng quét cả corpus rồi gắn bừa: điều kiện
`doc.body in ctx.observed_text` nghĩa là "tài liệu này đã về nguyên vẹn
từ một lần fetch sạch" — một đoạn snippet hay một bản bị cắt không tính.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.corpus.get(doc_id) -> Doc | None
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.

Cài đặt:  ReActAgent(..., middleware=[..., CitationChecker(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import unicodedata

from harness.middleware import Middleware

_MIN_SUPPORT_CHARS = 12


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _doc_supports(doc, norm_text: str) -> bool:
    if len(norm_text) < _MIN_SUPPORT_CHARS:
        return False
    for raw_line in doc.body.splitlines():
        norm_line = _norm(raw_line)
        if norm_line and norm_text in norm_line:
            return True
    return False


def _observed_doc_pools(ctx, corpus) -> tuple[list, list]:
    observed_text = getattr(ctx, "observed_text", "") or ""
    observations = getattr(ctx, "observations", None) or []
    truncated_prefixes = [
        obs.split(" [TRUNCATED:", 1)[0]
        for obs in observations
        if isinstance(obs, str) and " [TRUNCATED:" in obs
    ]

    full_docs: list = []
    partial_docs: list = []
    for doc in corpus.docs:
        body_stripped = doc.body.strip()
        if body_stripped and body_stripped in observed_text:
            full_docs.append(doc)
        elif (
            f'"doc_id": "{doc.doc_id}"' in observed_text
            or any(
                len(prefix) >= 40 and doc.body.startswith(prefix)
                for prefix in truncated_prefixes
            )
        ):
            partial_docs.append(doc)
    return full_docs, partial_docs


class CitationChecker(Middleware):
    """Trỏ mỗi claim về đúng tài liệu thật sự chứa câu đó."""

    name = "citation_checker"

    def after_agent(self, ctx, report):
        if not isinstance(report, dict):
            return {}
        claims = report.get("claims")
        corpus = getattr(ctx, "corpus", None)
        if not isinstance(claims, list) or not claims or corpus is None:
            return report

        full_docs, partial_docs = _observed_doc_pools(ctx, corpus)
        reattributed = 0

        for claim in claims:
            if not isinstance(claim, dict):
                continue
            text = claim.get("text")
            if not isinstance(text, str) or not text.strip():
                continue

            norm_text = _norm(text)
            raw_doc_id = claim.get("doc_id")
            doc_id = raw_doc_id.strip() if isinstance(raw_doc_id, str) else ""
            current_doc = corpus.get(doc_id) if doc_id else None

            if current_doc is not None and _doc_supports(current_doc, norm_text):
                if doc_id != raw_doc_id:
                    claim["doc_id"] = doc_id
                continue

            matched = next(
                (doc for doc in full_docs if _doc_supports(doc, norm_text)),
                None,
            )
            if matched is None:
                matched = next(
                    (doc for doc in partial_docs if _doc_supports(doc, norm_text)),
                    None,
                )
            if matched is not None:
                claim["doc_id"] = matched.doc_id
                reattributed += 1

        ctx.state["citations_reattributed"] = reattributed
        report["citations"] = sorted(
            {
                c["doc_id"].strip()
                for c in claims
                if isinstance(c, dict)
                and isinstance(c.get("doc_id"), str)
                and c["doc_id"].strip()
            }
        )
        return report
