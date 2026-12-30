"""Stateless dialogue for a Vietnamese telecom demo. No real account actions."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from src.common.constants import AGE_GROUPS

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False, strict=True)]
Style = Literal["auto", "standard", "brief", "guided"]
State = Literal["open", "power", "signal", "retry", "usage", "handoff", "ended"]
Topic = Literal["wifi", "internet_plan", "mobile_data", "billing", "complaint", "agent",
                "greeting", "resolved", "unknown", "power_on", "power_off", "signal_red",
                "signal_ok", "still_offline", "light_use", "heavy_use", "clarify"]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class AgeScores(Payload):
    probs: dict[str, Probability] = Field(examples=[dict(zip(AGE_GROUPS, [.05, .3, .4, .2, .05]))])
    warnings: list[Text] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def check_distribution(self):
        if set(self.probs) != set(AGE_GROUPS) or abs(sum(self.probs.values()) - 1) > 1e-4:
            raise ValueError("Cần đủ 5 điểm nhóm tuổi có tổng bằng 1.")
        return self


class IntentInput(Payload):
    text: Text = Field(examples=["Mạng Wi-Fi nhà tôi không vào được."])
    state: State = "open"


class Options(Payload):
    style: Style = "auto"
    age: AgeScores | None = None


class PersonalizeInput(Options):
    intent: Topic
    state: State = "open"


class CallInput(Options):
    action: Literal["start", "turn", "end"] = "turn"
    state: State = "open"
    text: Text | None = Field(default=None, examples=["Tôi muốn xem hóa đơn."])

    @model_validator(mode="after")
    def valid_turn(self):
        if self.action == "turn" and (not self.text or self.state == "ended"):
            raise ValueError("Lượt nói cần nội dung và cuộc gọi đang mở.")
        return self


class SpeechInput(Payload):
    text: Text = Field(examples=["Xin chào, tôi có thể hỗ trợ bạn điều gì?"])
    speed: float = Field(default=1.0, ge=.8, le=1.25, allow_inf_nan=False)


def uncertainty(age: AgeScores | None) -> dict:
    # Demonstration policy, not a calibrated probability or a verified identity.
    result = {"use_age": False, "group": None, "score": None, "margin": None,
              "min_score": .60, "min_margin": .25, "reasons": []}
    if age is None:
        result["reasons"].append("Không có điểm tuổi cho lượt này.")
        return result
    first, second = sorted(AGE_GROUPS, key=age.probs.get, reverse=True)[:2]
    score = age.probs[first]
    margin = score - age.probs[second]
    result.update(group=first, score=score, margin=round(margin, 6))
    if score < result["min_score"]:
        result["reasons"].append("Điểm cao nhất dưới 60%.")
    if margin + 1e-9 < result["min_margin"]:
        result["reasons"].append("Hai nhóm đầu cách nhau dưới 25 điểm phần trăm.")
    if age.warnings:
        result["reasons"].append("Bản ghi có cảnh báo chất lượng âm thanh.")
    result["use_age"] = not result["reasons"]
    return result


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d").replace("Đ", "d"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = " ".join(re.findall(r"[a-z0-9]+", text))
    text = re.sub(r"\b(wi fi|quai phai|qua phai|vai fai|oai phai|wai fai|quay phay|wi fai)\b", "wifi", text)
    text = re.sub(r"\b(bon|4) (gi|g|ghi|di|gie)\b", "4g", text)
    return re.sub(r"\b(nam|5) (gi|g|ghi|di|gie)\b", "5g", text)


# Example utterances are authored for this demo, not training data from customers.
EXAMPLES = {
    "wifi": ["Mạng wifi nhà tôi không vào được", "mất kết nối internet", "mạng chậm quá",
             "không có mạng", "wifi bị lỗi", "mạng nhà tôi bị rớt liên tục", "wifi yếu", "modem không sáng"],
    "internet_plan": ["tư vấn gói cước internet", "tôi muốn lắp mạng tại nhà", "đăng ký wifi",
                      "gói cáp quang", "giá lắp đặt mạng", "gói internet gia đình"],
    "mobile_data": ["đăng ký 4g", "mua thêm data", "gói cước 5G", "mạng di động", "hết dung lượng",
                    "đăng ký dữ liệu di động", "có gói data nào"],
    "billing": ["tra cứu hóa đơn", "tiền cước tháng này", "xem lịch sử thanh toán",
                "tôi muốn đóng tiền mạng", "cước phí bao nhiêu", "kiểm tra công nợ"],
    "complaint": ["tôi muốn khiếu nại", "phản ánh dịch vụ", "bị trừ tiền sai", "tính cước nhầm",
                  "dịch vụ quá tệ", "tôi không hài lòng"],
    "agent": ["cho tôi gặp nhân viên", "chuyển máy", "gặp tổng đài viên", "nói chuyện với tư vấn viên",
              "gặp người thật", "kết nối kỹ thuật viên"],
}
LABELS = {
    "wifi": "Sự cố Wi-Fi", "internet_plan": "Internet gia đình", "mobile_data": "Dữ liệu di động",
    "billing": "Tra cứu hóa đơn", "complaint": "Khiếu nại", "agent": "Gặp nhân viên",
    "unknown": "Chưa rõ yêu cầu", "greeting": "Chào hỏi", "resolved": "Đã xử lý",
    "power_on": "Đèn nguồn sáng", "power_off": "Đèn nguồn tắt", "signal_red": "Đèn báo đỏ",
    "signal_ok": "Không có đèn đỏ", "still_offline": "Vẫn mất mạng",
    "light_use": "Nhu cầu cơ bản", "heavy_use": "Nhiều thiết bị", "clarify": "Cần xác nhận",
}
# Explicit requests and negative answers take priority over lexical overlap.
KEYWORDS = {
    "agent": r"gap (nguoi|nhan vien|tong dai|tu van|ky thuat)|chuyen (may|cho nhan vien)|tong dai vien|nguoi that|tu van vien|nhan vien ho tro",
    "complaint": r"khieu nai|phan anh|khong hai long|tru tien (sai|nham|vo ly)|tinh (sai|nham)|cuoc (sai|nham)",
    "billing": r"hoa don|tien cuoc|thanh toan|cong no|dong tien|cuoc thang",
    "mobile_data": r"4g|5g|data|di dong|dung luong",
    "internet_plan": r"lap (dat )?(mang|wifi|internet)|goi (cuoc )?(internet|cap quang|wifi|mang)|dang ky (wifi|mang|internet)|cap quang",
    "wifi": r"wifi|mat mang|mat ket noi|modem|mang (yeu|cham|lag|chap chon|hong|bi|khong)|khong (vao|co) (duoc )?mang",
}


@lru_cache(maxsize=1)
def _index():
    from sklearn.feature_extraction.text import TfidfVectorizer
    corpus = [(key, normalize(example)) for key, phrases in EXAMPLES.items() for example in phrases]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    return vectorizer, vectorizer.fit_transform([s for _, s in corpus]), [k for k, _ in corpus]


def identify(text: str, state: State = "open") -> dict:
    message = normalize(text)

    def match(intent, method="context", similarity=None):
        return {"intent": intent, "label": LABELS[intent], "method": method, "similarity": similarity}

    if state in PROMPTS and re.search(r"\b((chua|khong) (hieu|ro|biet|nghe)|nhac lai|noi lai|hoi lai)\b", message):
        return match("clarify")
    if re.search(r"\b(da vao duoc|da co mang|duoc roi|het loi|da khac phuc|da ket noi)\b", message):
        if not re.search(r"\b(khong|chua|chang)\b", message):
            return match("resolved")
    if state == "handoff":
        if message in ("co", "co a", "vang", "duoc", "dong y", "ok", "dung roi"):
            return match("agent")
        if message in ("khong", "thoi", "khong can"):
            return match("greeting")
    new_topic = r"\b(hoa don|nhan vien|khieu nai|goi|data|dang ky|5g|4g|thanh toan|tien cuoc|lap mang)\b"
    if state in ("power", "signal", "retry") and not re.search(new_topic, message):
        # Prefer an explicit observation to a stray "có" or "không" elsewhere in a long answer.
        if state == "power" and re.search(r"\bden\b", message):
            if re.search(r"\b(khong|chua|chang) (he |con )?(thay |co )?den\b", message):
                return match("power_off")
            lamp = re.search(r"\bden\b.{0,75}?\b((?:khong|chua|chang)(?: con)? sang|tat|sang)\b", message)
            if lamp:
                return match("power_on" if lamp[1] == "sang" else "power_off")
        if state == "signal" and re.search(r"\bden\b.{0,60}\bdo\b", message):
            absent = re.search(r"\b(khong|chua|chang) (he |con )?(thay |co )?(den|bao|nhay|sang|mau|do)\b", message)
            return match("signal_ok" if absent else "signal_red")
        if state == "retry" and re.search(r"\b(khong|chua|chang) (vao|truy cap|ket noi) (duoc )?(mang|wifi|internet)\b", message):
            return match("still_offline")
        negative = re.search(r"\b(khong|chua|tat|van loi|van mat)\b", message)
        positive = re.search(r"\b(co|vang|sang|dang do|roi|duoc|dung)\b", message)
        if len(message.split()) <= 10 and (negative or positive) and "internet" not in message:
            return match({"power": "power_off" if negative else "power_on",
                          "signal": "signal_ok" if negative else "signal_red",
                          "retry": "still_offline" if negative else "resolved"}[state])
    if state == "usage":
        if re.search(r"\b(nhieu|game|tro choi|hop|truc tuyen|4k|lam viec)\b", message):
            return match("heavy_use")
        if re.search(r"\b(it|co ban|doc bao|luot web|mot nguoi|mot minh)\b", message):
            return match("light_use")
    for intent, pattern in KEYWORDS.items():
        if re.search(r"\b(?:" + pattern + r")\b", message):
            return match(intent, "keyword")
    if message in ("alo", "xin chao", "chao", "chao ban", "alo xin chao"):
        return match("greeting", "keyword")
    # A high cosine score on a few common words alone is not a telecom request.
    if re.search(r"\b(mang|wifi|internet|modem|cuoc|phi|goi|dich vu|tru tien|ky thuat|ho tro|tu van|nhan vien|sim|dang ky)\b", message):
        vectorizer, matrix, labels = _index()
        scores = (matrix @ vectorizer.transform([message]).T).toarray().ravel()
        best = int(scores.argmax())
        other = max(s for lab, s in zip(labels, scores) if lab != labels[best])
        if scores[best] >= .48 and scores[best] - other >= .10:
            return match(labels[best], "tfidf", round(float(scores[best]), 3))
    return match("unknown" if state == "open" else "clarify", "fallback")


# Each row has a concise action, extra guidance, a next question and its expected state.
ANSWERS = {
    "wifi": ("Hãy kiểm tra đèn nguồn trên bộ phát Wi-Fi.", "Đèn này thường có chữ Power, nằm gần nút bật nguồn.",
             "Đèn nguồn có sáng không?", "power"),
    "power_off": ("Hãy kiểm tra nút nguồn và dây cấp điện của bộ phát.", "Nếu đèn vẫn tắt, hãy liên hệ kỹ thuật trước khi thử lại.",
                  "Bây giờ đèn có sáng không?", "power"),
    "power_on": ("Hãy nhìn các đèn còn lại trên bộ phát.", "Tìm đèn báo tín hiệu quang, thường có chữ LOS.",
                 "Có đèn nào báo đỏ không?", "signal"),
    "signal_red": ("Đường truyền có thể đang gặp sự cố. Bạn nên liên hệ kỹ thuật.", "Bạn có thể báo với kỹ thuật rằng đèn tín hiệu đang đỏ.",
                   "Bạn muốn mô phỏng gặp nhân viên không?", "handoff"),
    "signal_ok": ("Hãy tắt rồi bật lại Wi-Fi trên điện thoại.", "Chọn lại đúng tên mạng nhà bạn và mở thử một trang web.",
                  "Bạn đã vào mạng được chưa?", "retry"),
    "still_offline": ("Hãy thử kết nối từ một thiết bị khác.", "Nếu nhiều thiết bị cùng mất mạng, bạn nên báo lỗi đường truyền.",
                      "Bạn có thể nói gặp nhân viên để xem bước tiếp theo.", "open"),
    "internet_plan": ("Mình sẽ giúp bạn chọn gói Internet gia đình.", "Nhu cầu sử dụng cùng lúc quan trọng hơn tổng số thiết bị trong nhà.",
                      "Bạn chủ yếu lướt web hay dùng nhiều thiết bị cùng lúc?", "usage"),
    "light_use": ("Bạn có thể bắt đầu với gói Internet cơ bản.", "Hãy so sánh giá sau khuyến mãi, phí lắp đặt và thời gian cam kết.", "", "open"),
    "heavy_use": ("Bạn nên tham khảo gói băng thông cao.", "Nếu thường họp trực tuyến, hãy kiểm tra cả tốc độ tải lên và vùng phủ Wi-Fi.", "", "open"),
    "mobile_data": ("Mở ứng dụng của nhà mạng và chọn mục gói dữ liệu di động.", "So sánh dung lượng, thời hạn và tùy chọn gia hạn trước khi đăng ký.",
                    "Bản mô phỏng này không kích hoạt gói cước.", "open"),
    "billing": ("Trong ứng dụng nhà mạng, chọn mục hóa đơn rồi chọn tháng cần xem.",
                "Bạn có thể đối chiếu tiền thuê bao và từng khoản phát sinh với lịch sử thanh toán.",
                "Bản mô phỏng không truy cập được tài khoản thực.", "open"),
    "complaint": ("Rất tiếc vì sự cố này. Bạn hãy ghi lại thời điểm và nội dung phát sinh để phản ánh với nhà mạng.",
                  "Nếu liên quan đến cước, hãy chuẩn bị hóa đơn đã che thông tin cá nhân.",
                  "Phiên mô phỏng chưa gửi khiếu nại thực tế.", "open"),
    "agent": ("Trong bản mô phỏng, yêu cầu gặp nhân viên được chuyển đến hàng chờ minh họa.",
              "Để được hỗ trợ thật, hãy liên hệ tổng đài chính thức của nhà mạng.", "Không có cuộc gọi nào được thực hiện.", "open"),
    "resolved": ("Rất vui vì bạn đã xử lý được sự cố.", "", "Bạn cần hỗ trợ gì thêm không?", "open"),
    "unknown": ("Mình chưa rõ yêu cầu.", "", "Bạn muốn báo lỗi mạng, hỏi gói cước, xem hóa đơn hay gặp nhân viên?", "open"),
    "greeting": ("Xin chào, đây là tổng đài mô phỏng.", "", "Bạn cần hỗ trợ vấn đề gì?", "open"),
}
PROMPTS = {"power": "Đèn nguồn có sáng không?", "signal": "Có đèn nào báo đỏ không?",
           "handoff": "Bạn muốn mô phỏng gặp nhân viên không?",
           "retry": "Bạn đã vào mạng được chưa?", "usage": "Bạn chủ yếu lướt web hay dùng nhiều thiết bị?"}


def personalize(options: PersonalizeInput):
    age = uncertainty(options.age)
    style = options.style
    source = "preference"
    if style == "auto":
        # Age may only adjust presentation when a user explicitly supplied a usable estimate.
        style = "standard"
        source = "default"
        if age["use_age"]:
            source = "age_hint"
            if age["group"] in ("50-64", "65+"):
                style = "guided"
            elif age["group"] == "18-29":
                style = "brief"
    if options.intent == "clarify":
        pieces = ["Mình chưa nghe rõ.", PROMPTS.get(options.state, "Bạn có thể nói lại yêu cầu không?")]
        next_state = options.state
    else:
        base, detail, question, next_state = ANSWERS[options.intent]
        pieces = [base, detail if style != "brief" else "", question]
    reply = " ".join(s for s in pieces if s)
    if style == "guided" and options.intent in ("wifi", "billing", "mobile_data", "power_on", "signal_ok"):
        reply = "Mình sẽ hướng dẫn từng bước. " + reply
    return {"reply": reply, "style": style, "source": source, "next_state": next_state,
            "speed": {"guided": .88, "brief": 1.08, "standard": 1.0}[style], "uncertainty": age}


def call(payload: CallInput):
    if payload.action == "end":
        return {"next_state": "ended", "reply": "Cảm ơn bạn đã gọi. Chúc bạn một ngày tốt lành!",
                "speed": 1., "action": "end"}
    if payload.action == "start":
        return {"next_state": "open", "reply": "Xin chào, đây là tổng đài mô phỏng. Bạn cần hỗ trợ gì?",
                "speed": 1., "action": "start"}
    recognized = identify(payload.text, payload.state)
    response = personalize(PersonalizeInput(intent=recognized["intent"], state=payload.state,
                                           style=payload.style, age=payload.age))
    return {"action": "turn", **recognized, **response}
