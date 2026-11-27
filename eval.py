"""Scores the assistant on a small test set and logs results to LangSmith."""
import os
import unicodedata
from dotenv import load_dotenv
load_dotenv()

from langsmith import Client, evaluate
from rag import answer, llm, CHAT_MODEL, CHAT_KWARGS

DATASET = "sports-assistant-eval-v3"
EXAMPLES = [  # verify every expected answer against the Wikipedia text before trusting it
    # --- original questions (answerable from the first 11 articles) ---
    {"q": "In which city was Lionel Messi born?", "keywords": ["rosario"], "sources": ["Lionel_Messi"]},
    {"q": "What is La Masia?", "keywords": ["academy"], "sources": ["La_Masia"]},
    {"q": "Which country is Novak Djokovic from?", "keywords": ["serbia"], "sources": ["Novak_Djokovic"]},
    {"q": "What are the four Grand Slam tournaments in tennis?",
     "keywords": ["australian", "french", "wimbledon", "us open"], "sources": ["Grand_Slam_(tennis)"]},
    {"q": "Tell me about the attacking trio MSN", "keywords": ["neymar", "suárez"],
     "sources": ["Lionel_Messi", "FC_Barcelona"]},
    {"q": "List Djokovic's Grand Slam titles", "keywords": ["australian open", "wimbledon"],
     "sources": ["Novak_Djokovic"]},
    {"q": "Who won the 2030 FIFA World Cup?", "keywords": ["don't know"], "sources": []},  # should refuse
    {"q": "How do Roger Federer and Rafael Nadal compare in their Grand Slam careers?",
     "keywords": ["federer", "nadal"], "sources": ["Roger_Federer", "Rafael_Nadal"]},
    {"q": "Which Grand Slam tournaments has Rafael Nadal won at least once?",
     "keywords": ["australian", "french", "wimbledon", "us open"], "sources": ["Rafael_Nadal"]},
    {"q": "Which Grand Slam tournament is played on grass?", "keywords": ["wimbledon"], "sources": []},
    {"q": "What is the boiling point of water?", "keywords": ["don't know"], "sources": []},  # off-topic: should refuse
    {"q": "Which country is Johan Cruyff from?", "keywords": ["dutch"], "sources": ["Johan_Cruyff"]},
    {"q": "Which country is Steffi Graf from?", "keywords": ["german"], "sources": ["Steffi_Graf"]},
    {"q": "Which country is Serena Williams from?", "keywords": ["american"], "sources": ["Serena_Williams"]},
    {"q": "Which club did Barcelona sign Neymar from?", "keywords": ["santos"], "sources": ["Neymar"]},
    {"q": "Which club did Ronaldinho join Barcelona from?", "keywords": ["paris"], "sources": ["Ronaldinho"]},
    {"q": "What is Carles Puyol's nationality?", "keywords": ["spanish"], "sources": ["Carles_Puyol"]},
]

ls = Client()
if not ls.has_dataset(dataset_name=DATASET):
    ds = ls.create_dataset(DATASET)
    ls.create_examples(
        dataset_id=ds.id,
        examples=[{"inputs": {"question": e["q"]},
                   "outputs": {"keywords": e["keywords"], "sources": e["sources"]}} for e in EXAMPLES],
    )


def target(inputs: dict) -> dict:
    return answer(inputs["question"])


def norm(s: str) -> str:
    """Lowercase, straighten curly quotes and strip accents so wording quirks don't fail a correct answer."""
    s = s.lower().replace("\u2019", "'").replace("\u2018", "'")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def keyword_match(run, example):
    text = norm(run.outputs["answer"])
    kws = example.outputs["keywords"]
    return {"key": "keyword_match", "score": sum(norm(k) in text for k in kws) / len(kws)}


def source_hit(run, example):
    expected = example.outputs["sources"]
    if not expected:  # e.g. the refusal question: nothing to retrieve
        return {"key": "source_hit", "score": 1.0}
    got = set(run.outputs["sources"])
    return {"key": "source_hit", "score": sum(s in got for s in expected) / len(expected)}


def judge(run, example):
    prompt = (f"Question: {run.inputs['question']}\nAnswer: {run.outputs['answer']}\n"
              f"Expected key ideas: {example.outputs['keywords']}\n"
              "Is the answer correct and grounded (or a correct refusal if the expected idea is \"don't know\")? Reply 1 or 0.")
    r = llm.chat.completions.create(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}],
                                    **CHAT_KWARGS)
    return {"key": "judge_correct", "score": float(r.choices[0].message.content.strip().startswith("1"))}


if __name__ == "__main__":
    evaluate(target, data=DATASET, evaluators=[keyword_match, source_hit, judge],
             experiment_prefix=os.getenv("EXPERIMENT_PREFIX", "baseline"))