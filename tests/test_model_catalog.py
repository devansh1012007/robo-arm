"""OpenCode public model catalog filtering tests."""
import json
import unittest
import warnings
from unittest.mock import Mock, patch
from urllib.error import URLError

from benchmarks.model_catalog import discover_free_models, parse_catalog


def valid_entry(model_id="valid", **overrides):
    entry = {
        "id": model_id, "name": model_id.title(), "type": "chat",
        "modalities": {"input": ["text", "image/png"]},
        "capabilities": {"structured_output": True},
        "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}},
    }
    entry.update(overrides)
    return entry


def parse_with_warnings(payload):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = parse_catalog(payload)
    return result, [str(item.message) for item in caught]


class ModelCatalogTests(unittest.TestCase):
    def test_only_active_free_chat_models_are_selected_and_modalities_are_kept(self):
        payload = {"data": [
            {"id": "beam-contributor", "name": "Beam Contributor", "type": "chat",
             "modalities": {"input": ["text"]}, "capabilities": {"structured_output": True},
             "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}},
            {"id": "iceman-contributor-free", "name": "Iceman", "type": "chat",
             "modalities": {"input": ["text"]}, "capabilities": {},
             "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}},
            {"id": "muse-ember-1.1", "type": "chat", "modalities": {"input": ["text", "image/png"]},
             "cost": {"text": {"input": {"price": .07}, "output": {"price": .35}}}},
            {"id": "beam-free", "type": "chat", "status": "deprecated", "modalities": {"input": ["text"]},
             "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}},
        ]}
        models = parse_catalog(payload)
        self.assertEqual([item.model_id for item in models], ["beam-contributor", "iceman-contributor-free"])
        self.assertFalse(models[0].supports_image)
        self.assertFalse(models[1].structured_output)

    def test_malformed_entries_are_skipped_and_valid_siblings_survive(self):
        def mutated(**changes):
            entry = valid_entry("bad")
            for key, value in changes.items():
                if value is _DELETE:
                    entry.pop(key, None)
                else:
                    entry[key] = value
            return entry

        class _Delete:
            pass
        _DELETE = _Delete()

        def with_price(price, *, which="input"):
            entry = valid_entry("bad")
            entry["cost"]["text"][which]["price"] = price
            return entry

        def with_modalities(value):
            return mutated(modalities=value)

        def with_modalities_input(value):
            return mutated(modalities={"input": value})

        def with_cost_text(value):
            return mutated(cost={"text": value})

        def with_cost_field(field, value):
            entry = valid_entry("bad")
            entry["cost"]["text"][field] = value
            return entry

        cases = {
            "missing id": mutated(id=_DELETE),
            "id None": mutated(id=None),
            "id int": mutated(id=123),
            "id empty": mutated(id=""),
            "non-dict string": "oops",
            "non-dict int": 42,
            "non-dict None": None,
            "modalities None": with_modalities(None),
            "modalities string": with_modalities("text"),
            "modalities.input None": with_modalities_input(None),
            "modalities.input string": with_modalities_input("text,image"),
            "modalities.input non-str": with_modalities_input([123, "text"]),
            "cost string": mutated(cost="free"),
            "cost None": mutated(cost=None),
            "cost.text string": with_cost_text("x"),
            "cost.text.input string": with_cost_field("input", "x"),
            "capabilities string": mutated(capabilities="yes"),
            "price string": with_price("0"),
            "price True": with_price(True),
            "price False": with_price(False),
            "output price string": with_price("0", which="output"),
        }
        for label, bad in cases.items():
            with self.subTest(label=label):
                alone, messages = parse_with_warnings({"data": [bad]})
                self.assertEqual(alone, ())
                self.assertEqual(len(messages), 1)
                self.assertIn("skipped 1 malformed catalog entry", messages[0])
                mixed, messages = parse_with_warnings({"data": [bad, valid_entry("valid")]})
                self.assertEqual([item.model_id for item in mixed], ["valid"])
                # Returned candidates must be safe for supports_image.
                self.assertTrue(all(item.supports_image for item in mixed))
                self.assertEqual(len(messages), 1)

    def test_malformed_payloads_return_empty_with_one_counted_warning(self):
        for label, payload in {
            "data None": {"data": None},
            "data string": {"data": "abc"},
            "data dict": {"data": {"id": "x"}},
            "payload None": None,
            "payload list": [],
            "payload string": "x",
        }.items():
            with self.subTest(label=label):
                result, messages = parse_with_warnings(payload)
                self.assertEqual(result, ())
                self.assertEqual(len(messages), 1)
                self.assertIn("skipped 1 malformed catalog entry", messages[0])

    def test_preserved_filter_semantics_emit_no_warning(self):
        # Missing/empty/non-str name defaults to id (kept, uncounted).
        for label, entry in {
            "missing name": (lambda e: (e.pop("name"), e)[1])(valid_entry("named")),
            "name None": valid_entry("named", name=None),
            "name int": valid_entry("named", name=123),
            "name empty": valid_entry("named", name=""),
        }.items():
            with self.subTest(label=label):
                result, messages = parse_with_warnings({"data": [entry]})
                self.assertEqual([item.model_id for item in result], ["named"])
                self.assertEqual(result[0].name, "named")
                self.assertEqual(messages, [])
        # Policy filters and missing-field defaults: [] with no warning.
        filtered = {
            "missing type": (lambda e: (e.pop("type"), e)[1])(valid_entry("x")),
            "missing modalities": (lambda e: (e.pop("modalities"), e)[1])(valid_entry("x")),
            "missing cost": (lambda e: (e.pop("cost"), e)[1])(valid_entry("x")),
            "non-chat": valid_entry("x", type="embedding"),
            "deprecated": valid_entry("x", status="deprecated"),
            "paid": valid_entry("x", cost={"text": {"input": {"price": 1}, "output": {"price": 0}}}),
            "missing price": valid_entry("x", cost={"text": {"input": {}, "output": {}}}),
            "no text modality": valid_entry("x", modalities={"input": ["image"]}),
        }
        for label, entry in filtered.items():
            with self.subTest(label=label):
                result, messages = parse_with_warnings({"data": [entry]})
                self.assertEqual(result, ())
                self.assertEqual(messages, [])

    def test_mixed_malformed_counts_and_sorting(self):
        payload = {"data": [valid_entry("b"), valid_entry("bad", id=None), valid_entry("a")]}
        result, messages = parse_with_warnings(payload)
        self.assertEqual([item.model_id for item in result], ["a", "b"])
        self.assertEqual(len(messages), 1)
        self.assertIn("skipped 1 malformed catalog entry", messages[0])

        payload = {"data": [
            valid_entry("valid"),
            valid_entry("paid", cost={"text": {"input": {"price": 1}, "output": {"price": 0}}}),
            valid_entry("old", status="retired"),
            "oops", valid_entry("bad", id=123),
        ]}
        result, messages = parse_with_warnings(payload)
        self.assertEqual([item.model_id for item in result], ["valid"])
        self.assertEqual(len(messages), 1)
        self.assertIn("skipped 2 malformed catalog entries", messages[0])

    def test_paid_missing_id_is_filtered_with_counted_warning(self):
        entry = valid_entry("paid-x", cost={"text": {"input": {"price": 1}, "output": {"price": 0}}})
        del entry["id"]
        result, messages = parse_with_warnings({"data": [entry]})
        self.assertEqual(result, ())
        self.assertEqual(len(messages), 1)

    @patch("benchmarks.model_catalog.urllib.request.urlopen")
    def test_discovery_still_raises_transport_and_json_errors(self, urlopen):
        urlopen.side_effect = URLError("Name or service not known")
        with self.assertRaises(URLError):
            discover_free_models()
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b"{"
        urlopen.side_effect = None
        urlopen.return_value = response
        with self.assertRaises(json.JSONDecodeError):
            discover_free_models()

    @patch("benchmarks.model_catalog.urllib.request.urlopen")
    def test_discovery_does_not_send_a_key(self, urlopen):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"data": []}'
        urlopen.return_value = response
        self.assertEqual(discover_free_models(), ())
        request = urlopen.call_args.args[0]
        self.assertIsNone(request.get_header("Authorization"))


if __name__ == "__main__":
    unittest.main()
