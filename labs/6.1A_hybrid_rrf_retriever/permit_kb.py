"""
Chapter 6.1A Lab: the Riverbend County Permits knowledge base (read only).

Every passage, form code, fee, and question here is made up. "Riverbend County"
is a fictional county.

CONCEPTS and LEXICON are the lab's stand-in for an embedding model: each word in
the lexicon counts toward one of 11 concepts. A real embedding model learns
hundreds or thousands of dimensions from text; this one was written by hand so
that you can read why it matches or misses.
"""

from __future__ import annotations

STOPWORDS = frozenset(
    "a an the of to for in on at by is are was be it its i my me we you your do does "
    "did can how what when which who will if and or with this that as from after "
    "before about any per all".split()
)


def _chunk(chunk_id: str, title: str, text: str) -> dict:
    """One passage record. Only `text` is indexed."""
    doc, index = chunk_id.split("#")
    return {
        "id": chunk_id,
        "doc": doc,
        "title": title,
        "chunk_index": int(index),
        "text": text,
    }


CHUNKS = [
    _chunk(
        "KB-01#1",
        "Permit renewals",
        "Renewal of expired permits. A permit that has expired can be renewed online "
        "up to 90 days after its expiration date. After 90 days the holder must "
        "submit a new application.",
    ),
    _chunk(
        "KB-01#2",
        "Permit renewals",
        "The renewal fee is half of the original permit fee. Renewals are processed "
        "within 3 business days.",
    ),
    _chunk(
        "KB-02#1",
        "Sidewalk vendors",
        "PX-4471 is the sidewalk vendor form. The PX-4471 fee is $37 per year and "
        "covers one cart or table.",
    ),
    _chunk(
        "KB-02#2",
        "Sidewalk vendors",
        "Sidewalk vendors must display the permit on the cart and keep a clear path "
        "of 4 feet for pedestrians.",
    ),
    _chunk(
        "KB-03#1",
        "Food trucks",
        "Form PX-4417 is the food truck application. The fee is $210 per year and "
        "the truck must pass a fire inspection.",
    ),
    _chunk(
        "KB-03#2",
        "Food trucks",
        "Food trucks may park in a metered space for up to 4 hours.",
    ),
    _chunk(
        "KB-04#1",
        "Block parties and festivals",
        "Form EV-2290 covers block parties and street festivals. Submit the form at "
        "least 11 business days before the event.",
    ),
    _chunk(
        "KB-04#2",
        "Block parties and festivals",
        "Amplified sound at an approved event must stop by 10 pm.",
    ),
    _chunk(
        "KB-05#1",
        "Construction noise",
        "Construction noise is allowed from 7 am to 7 pm on weekdays. Report "
        "violations through the noise hotline.",
    ),
    _chunk(
        "KB-06#1",
        "Tree removal",
        "Removing a protected oak requires form TR-0815 and an arborist report. The "
        "application fee is $65.",
    ),
    _chunk(
        "KB-06#2",
        "Tree removal",
        "Pruning that removes less than 20 percent of the canopy needs no permit.",
    ),
    _chunk(
        "KB-07#1",
        "Fences",
        "A fence taller than 6 feet needs a permit and a site inspection.",
    ),
    _chunk(
        "KB-08#1",
        "Refunds",
        "Refunds are issued only when an application is withdrawn before the "
        "inspection. Refunds are mailed within 30 days.",
    ),
    _chunk(
        "KB-09#1",
        "Farmers market stalls",
        "Form PX-4711 is the farmers market stall application. The fee is $45 per "
        "season.",
    ),
    _chunk(
        "KB-10#1",
        "Paying fees",
        "Paying permit fees: every application form has a fee. Pay the fee when you "
        "submit the form, by card or check.",
    ),
]

# The order of CONCEPTS is the order of the vector's dimensions.
LEXICON = {
    "RENEW": "renew renewal renewals renewed renewing extend extension expire expired "
    "expiration lapse lapsed",
    "FEE": "fee fees cost costs charge price pay payment",
    "REFUND": "refund refunds refunded reimburse reimbursed withdraw withdrawn cancel "
    "cancelled",
    "INSPECT": "inspection inspect inspector",
    "NOISE": "noise loud sound amplified quiet",
    "TREE": "tree trees oak pruning prune canopy arborist",
    "FENCE": "fence fences wall",
    "FORM": "form application apply submit",
    "TIME": "days hours weeks deadline ahead",
    "VENDOR": "vendor vendors cart truck trucks stall market",
    "EVENT": "event events party parties festival festivals",
}
CONCEPTS = list(LEXICON)


def _question(
    qid: str, kind: str, gold: str, question: str, fact: str | None = None
) -> dict:
    """One labeled question: `gold` is the single passage that answers it."""
    return {
        "qid": qid,
        "question": question,
        "gold": gold,
        "kind": kind,
        "fact": fact,
    }


QUESTIONS = [
    _question(
        "Q1",
        "paraphrase",
        "KB-01#1",
        "My permit lapsed last month. Can I still extend it?",
        "90",
    ),
    _question(
        "Q2",
        "paraphrase",
        "KB-08#1",
        "Will the county reimburse me if I cancel?",
        "inspection",
    ),
    _question(
        "Q3", "paraphrase", "KB-06#2", "Is it okay to cut back branches on my oak?"
    ),
    _question("Q4", "exact", "KB-02#1", "What does form PX-4471 cost?", "37"),
    _question("Q5", "exact", "KB-06#1", "What do I need for TR-0815?"),
    _question("Q6", "exact", "KB-03#1", "Which form is PX-4417?", "food truck"),
    _question(
        "Q7",
        "both",
        "KB-04#1",
        "How many days before a street festival must I submit the event form?",
    ),
    _question("Q8", "both", "KB-07#1", "Do I need an inspection for a tall fence?"),
]

# The prompt that answer_with_context sends: {passages} and {question} are filled in.
ANSWER_PROMPT = (
    "Answer the question using only the passages below. After each fact, cite the "
    "passage ID in square brackets, like [KB-01#1]. If the passages do not contain "
    "the answer, reply exactly: NOT FOUND\n"
    "\n"
    "Passages:\n"
    "{passages}\n"
    "\n"
    "Question: {question}\n"
    "Answer:"
)
