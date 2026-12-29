"""All prompts live here so that experiments are reproducible. Change them only through git commits."""

SYSTEM_RAG = (
    "أنت مساعد إداري. استخدم النص المعطى فقط. "
    "أجب عن السؤال كاملًا في جملة أو جملتين بلغة بسيطة، وإن كان السؤال عن مدة أو مبلغ أو شروط فاذكرها صراحة. "
    "انسخ الأرقام والمدد كما وردت حرفيًا دون تغيير أو إضافة. "
    "إن لم يوجد الجواب في النص فقل فقط: لا أجد الجواب في النصوص."
)

SYSTEM_ALONE = "أجب بالعربية البسيطة وباختصار."

ABSTAIN_PHRASE = "لا أجد الجواب في النصوص"


def rag_user_message(context: str, question: str) -> str:
    return f"النص:\n{context}\n\nالسؤال: {question}"
