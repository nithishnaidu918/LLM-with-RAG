"""Local API regression checks for citation, relevance and abstention."""
import unittest

from fastapi.testclient import TestClient
from app import app


class DocumentAnswers(unittest.TestCase):
    document = (
        "The archive opens at noon. The library opens at nine.\n"
        "For garden staff, access cards are blue.\n"
        "For garden access, staff should use the east entrance.\n"
        "The locker code is 4817."
    )

    def ask(self, question, document=None):
        with TestClient(app) as client:
            response = client.post("/api/documents/ask", json={
                "document": document or self.document, "question": question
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

    def test_phrase_order(self):
        self.check_answer("Which desk handles account recovery?", "Account recovery uses desk B.", 2,
                          "Recovery account uses desk A.\nAccount recovery uses desk B.")

    def test_no_match(self):
        data = self.ask("Which planets orbit Jupiter?")
        self.assertEqual((data["mode"], data["sources"]), ("no_match", []))

    def test_only_stopwords(self):
        self.assertEqual(self.ask("Can you tell me?")["mode"], "no_match")

    def test_long_document(self):
        doc = " ".join(["ordinary"] * 95 + ["The vault opens at midnight."])
        result = self.ask("When does the vault open?", doc)
        self.assertIn("midnight", result["answer"])
        self.assertIn(result["answer"], result["sources"][0]["text"])

    def test_unicode(self):
        self.check_answer("Où est le café?", "Le café est près du parc.", 2,
                          "Le musée est fermé.\nLe café est près du parc.")


if __name__ == "__main__":
    unittest.main()
