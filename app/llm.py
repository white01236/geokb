"""可选的大模型生成接口（OpenAI 兼容格式）。

未配置 GEOKB_LLM_API_KEY 时完全离线运行，问答自动使用抽取式回答。
"""

import json
import os
import urllib.request

SYSTEM_PROMPT = (
    "你是遥感与计算机视觉领域的个人知识库助手。"
    "只能依据下面提供的证据片段回答，不得编造证据中不存在的事实。"
    "每条关键结论后用 [编号] 标注引用，编号必须对应证据编号。"
    "若证据不足以回答，请明确说明「知识库中暂无足够依据」。"
)


def is_configured() -> bool:
    return bool(os.environ.get("GEOKB_LLM_API_KEY"))


def generate(query: str, evidence: list[dict]) -> str | None:
    """调用 OpenAI 兼容 /chat/completions；未配置或失败时返回 None 以降级。"""
    api_key = os.environ.get("GEOKB_LLM_API_KEY")
    if not api_key:
        return None
    base_url = os.environ.get("GEOKB_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("GEOKB_LLM_MODEL", "gpt-4o-mini")
    context = "\n\n".join(
        f"[{item['number']}] 《{item['title']}》{item.get('section', '')}（{item.get('source', '')}，"
        f"第 {item.get('paragraph', 1)} 段）\n{item['snippet']}"
        for item in evidence
    )
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"证据：\n{context}\n\n问题：{query}"},
        ],
    }
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
