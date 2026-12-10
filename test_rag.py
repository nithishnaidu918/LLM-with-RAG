"""Local API regression checks for citation, relevance and abstention."""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from app import app


class DocumentAnswers(unittest.TestCase):
    document = (
        "The archive opens at noon. The library opens at nine.\n"
        "For garden staff, access cards are blue.\n"
        "For garden access, staff should use the east entrance.\n"
        "The locker code is 4817."
    )

    def ask(self, question, document=None, use_reader=False):
        with TestClient(app) as client:
            response = client.post("/api/documents/ask", json={
                "document": document or self.document, "question": question, "use_reader": use_reader
            })
        self.assertEqual(response.status_code, 200)
        return response.json()

    def check_answer(self, question, expected, chunk, document=None):
        data = self.ask(question, document)
        self.assertEqual(data["citation"], chunk)
        self.assertEqual(data["answer"], expected)
        self.assertIn(expected, data["sources"][0]["text"])
        self.assertEqual(data["sources"][0]["chunk"], chunk)

    def test_precise_excerpt(self):
        self.check_answer("When does the library open?", "The library opens at nine.", 1)

    def test_related_passages(self):
        self.check_answer("Which entrance for garden access?", 
                          "For garden access, staff should use the east entrance.", 3)

    def test_numeric_answer(self):
        self.check_answer("What is the locker code?", "The locker code is 4817.", 4)

    def test_fee_paraphrase(self):
        self.check_answer("How much does registration cost?", "Registration fee: 450 rupees.", 2,
                          "Registration opens in June.\nRegistration fee: 450 rupees.")

    def test_deadline_paraphrase(self):
        self.check_answer("When are applications due?", "Application deadline: 12 March.", 2,
                          "Applications open in January.\nApplication deadline: 12 March.")

    def test_missing_detail(self):
        self.assertEqual(self.ask("What is the library budget?")["mode"], "no_match")

    def test_heading_value(self):
        self.check_answer("Who is the project owner?", "Project owner: Maya Rao", 1,
                          "Project owner:\nMaya Rao\n\nDelivery date: Friday")

    def test_phrase_order(self):
        self.check_answer("Which desk handles account recovery?", "Account recovery uses desk B.", 2,
                          "Recovery account uses desk A.\nAccount recovery uses desk B.")

    def test_no_match(self):
        data = self.ask("Which planets orbit Jupiter?")
        self.assertEqual((data["mode"], data["sources"]), ("no_match", []))

    def test_only_stopwords(self):
        self.assertEqual(self.ask("Can you tell me?")["mode"], "no_match")

    def test_markdown_table(self):
        doc = "| Plan | Storage |\n|---|---|\n| Starter | 5 GB |\n| Team | 40 GB |"
        self.check_answer("What storage for Team?", "Plan: Team; Storage: 40 GB", 2, doc)

    def test_two_independent_questions_offline(self):
        result = self.ask("When does the library open and what is the locker code?")
        self.assertEqual([(s["chunk"], s["quote"]) for s in result["sources"]],
                         [(1, "The library opens at nine."), (4, "The locker code is 4817.")])

    def test_partially_answerable_question(self):
        self.assertEqual(self.ask("When does the library open and what is the library budget?")["mode"],
                         "no_match")

    @patch("app.model_message", return_value='{"evidence":[{"chunk":1,"quote":"The archive opens at noon."},{"chunk":4,"quote":"4817"}]}')
    def test_reader_returns_multiple_citations(self, reader):
        data = self.ask("When does the archive open and what is the locker code?", use_reader=True)
        self.assertEqual([s["chunk"] for s in data["sources"]], [1, 4])
        for row in data["sources"]:
            self.assertIn(row["quote"], row["text"])

    @patch("app.model_message", return_value='{"evidence":[{"chunk":4,"quote":"9999"}]}')
    def test_reader_rejects_invented_value(self, reader):
        data = self.ask("What is the locker code?", use_reader=True)
        self.assertEqual(data["answer"], "The locker code is 4817.")
        self.assertEqual(data["mode"], "excerpt")

    @patch("app.model_message", return_value='{"evidence":[]}')
    def test_reader_can_abstain_despite_overlap(self, reader):
        self.assertEqual(self.ask("Who designed the library?", use_reader=True)["mode"], "no_match")

    @patch("app.model_message", return_value='{"evidence":[{"chunk":1,"quote":"eligible for a refund"}]}')
    def test_quote_preserves_negation_and_exception(self, reader):
        doc = "Sales are final. Buyers are not eligible for a refund unless the item arrived damaged."
        result = self.ask("Can buyers get a refund?", doc, use_reader=True)
        self.assertEqual(result["answer"], doc.split(". ", 1)[1])

    def test_combined_identity_and_method(self):
        with TestClient(app) as client:
            for engine in ("auto", "english", "general"):
                r = client.post("/api/chat", json={"engine": engine, "messages": [
                    {"role": "user", "content": "what was your model\nhow were you answering questions"}]})
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["answer"], "I'm Aiayn, your English-language AI assistant. "
                                 "I use your question and the conversation so far to generate a reply.")

    def test_long_document(self):
        doc = " ".join(["ordinary"] * 95 + ["The vault opens at midnight."])
        result = self.ask("When does the vault open?", doc)
        self.assertIn("midnight", result["answer"])
        self.assertIn(result["answer"], result["sources"][0]["text"])

    def test_labeled_retrieval_cases(self):
        from evaluate_rag import CASES
        for name, document, question, reference in CASES:
            with self.subTest(name=name):
                result = self.ask(question, document)
                if reference is None:
                    self.assertEqual(result["mode"], "no_match")
                else:
                    self.assertIn(reference, result["answer"])
                    self.assertIn(result["answer"], result["sources"][0]["text"])

    @patch("app.model_message")
    def test_long_document_search_rewrite(self, model):
        doc = ("The drill uses steel.\n" * 400) + "A gratuity of ten coins is customary."
        model.side_effect = ['{"queries":["gratuity"]}',
                             '{"evidence":[{"chunk":401,"quote":"ten coins"}]}']
        result = self.ask("How much should I tip?", doc, use_reader=True)
        self.assertEqual(result["citation"], 401)
        self.assertIn("ten coins", result["answer"])
        self.assertEqual(model.call_count, 2)

    @patch("app.model_message")
    def test_reader_considers_both_parts_in_long_document(self, model):
        import json
        doc = ("The archive opens at noon.\n" * 400) + "The locker code is 4817."
        def reader(messages, **kwargs):
            evidence = json.loads(messages[-1]["content"])["passages"]
            self.assertIn("401", evidence)
            return '{"evidence":[{"chunk":1,"quote":"at noon"},{"chunk":401,"quote":"4817"}]}'
        model.side_effect = reader
        result = self.ask("When does the archive open and what is the locker code?", doc, use_reader=True)
        self.assertEqual([s["chunk"] for s in result["sources"]], [1, 401])

    @patch("app.supported_turns", return_value=[("user", "What is gravity?")])
    @patch("app.general_reply", return_value="Gravity attracts masses.")
    def test_general_followup_keeps_prior_instructions(self, general, supported):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder, patch.dict("os.environ", MODEL_DIR=folder):
            Path(folder, "prompts.json").write_text("{}")
            history = [{"role":"user", "content":"Use exactly three words."},
                       {"role":"assistant", "content":"Okay."},
                       {"role":"user", "content":"What is gravity?"}]
            with TestClient(app) as client:
                result = client.post("/api/chat", json={"messages":history}).json()
        self.assertEqual(result["answer"], "Gravity attracts masses.")
        general.assert_called_once_with([(m["role"], m["content"]) for m in history])

    @patch("app.model_message", return_value='{"evidence":[{"chunk":1,"quote":"4817"}]}')
    def test_exact_quote_resolves_to_actual_source(self, reader):
        result = self.ask("What is the locker code?", use_reader=True)
        self.assertEqual((result["mode"], result["citation"]), ("grounded", 4))

    @patch("app.model_message", return_value='{"evidence":[{"chunk":1,"quote":"noon"}]}')
    def test_ambiguous_misnumbered_quote_uses_fallback(self, reader):
        doc = "First desk opens early.\nNorth desk closes at noon.\nSouth desk closes at noon."
        result = self.ask("When does the north desk close?", doc, use_reader=True)
        self.assertEqual((result["mode"], result["citation"]), ("excerpt", 2))

    def test_product_codes_do_not_cross_match(self):
        doc = "\n".join(f"AX-{i} warranty lasts {i - 100} months." for i in range(101, 115))
        self.check_answer("What is the warranty for AX-112?", "AX-112 warranty lasts 12 months.", 12, doc)
        self.assertEqual(self.ask("What is the warranty for AX-119?", doc)["mode"], "no_match")

    def test_unicode(self):
        self.check_answer("Où est le café?", "Le café est près du parc.", 2,
                          "Le musée est fermé.\nLe café est près du parc.")


if __name__ == "__main__":
    unittest.main()
