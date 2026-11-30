"""Regression checks for handwritten line parsing and medicine selection."""

from django.test import SimpleTestCase

from scanner.ml.handwritten_trocr import parse_line
from scanner.ml.medicine_matcher import decide_result


class HandwrittenLineMatchingTests(SimpleTestCase):
    def matcher(self, text):
        key = "".join(ch for ch in text.lower() if ch.isalnum())
        catalogue = {
            "lipitor": [
                {"name": "Lipitor 10mg Tablet", "brand": "LIPITOR", "salt": "atorvastatin (10mg)", "score": 100.0},
                {"name": "Lipitor 40mg Tablet", "brand": "LIPITOR", "salt": "atorvastatin (40mg)", "score": 100.0},
            ],
            "calpol": [
                {"name": "Calpol 250mg Suspension", "brand": "CALPOL", "salt": "paracetamol (250mg)", "score": 100.0},
                {"name": "Calpol 500mg Tablet", "brand": "CALPOL", "salt": "paracetamol (500mg)", "score": 100.0},
            ],
            "tabx": [{"name": "Tabix 200mg Tablet", "brand": "TABIX", "salt": "cefixime (200mg)", "score": 88.9}],
            "times": [{"name": "Times 100mg/2mg Tablet", "brand": "TIMES", "salt": "nimesulide + tizanidine", "score": 100.0}],
            "oelcon": [{"name": "Delcon Syrup", "brand": "DELCON", "salt": "chlorpheniramine (2mg/5ml) + phenylephrine (5mg/5ml)", "score": 83.3}],
            "levouni": [{"name": "Levofun 125mg Syrup", "brand": "LEVOFUN", "salt": "levofloxacin (125mg)", "score": 85.7}],
            "azee": [
                {"name": "Azee 500 Tablet", "brand": "AZEE", "salt": "azithromycin (500mg)", "score": 100.0},
                {"name": "Azee 250 Tablet", "brand": "AZEE", "salt": "azithromycin (250mg)", "score": 100.0},
            ],
            "tazee": [{"name": "Tazee 1000mg Injection", "brand": "TAZEE", "salt": "", "score": 100.0}],
            "dolo": [{"name": "Dolo 650 Tablet", "brand": "DOLO", "salt": "paracetamol (650mg)", "score": 100.0}],
            "pand": [{"name": "Pan-D Capsule PR", "brand": "PAN-D", "salt": "domperidone (30mg) + pantoprazole (40mg)", "score": 100.0}],
            "actemia": [
                {"name": "ACTEMRA 400 MG INJECTION", "brand": "ACTEMRA", "salt": "tocilizumab (400mg)", "score": 85.7},
                {"name": "ACTEMRA 200 MG INJECTION", "brand": "ACTEMRA", "salt": "tocilizumab (200mg)", "score": 85.7},
                {"name": "Acema 50mg Injection", "brand": "ACEMA", "salt": "", "score": 83.3},
            ],
            "remdec": [{"name": "Aredec 50 Injection", "brand": "AREDEC", "salt": "", "score": 83.3}],
            "agep": [{"name": "Age-P Tablet", "brand": "AGE-P", "salt": "methylcobalamin (750mcg) + pregabalin (75mg)", "score": 100.0}],
            "ocid": [{"name": "Ocid 20 Capsule", "brand": "OCID", "salt": "omeprazole (20mg)", "score": 100.0}],
            "oflazestoz": [
                {"name": "Oflazest 200mg Tablet", "brand": "OFLAZEST", "salt": "ofloxacin (200mg)", "score": 88.9},
                {"name": "Oflazest OZ 200mg/500mg Tablet", "brand": "OFLAZEST", "salt": "ofloxacin (200mg) + ornidazole (500mg)", "score": 88.9},
            ],
            "zerodol": [
                {"name": "Zerodol TH 4 Tablet", "brand": "ZERODOL", "salt": "aceclofenac (100mg) + thiocolchicoside (4mg)", "score": 100.0},
                {"name": "Zerodol PT Tablet", "brand": "ZERODOL", "salt": "aceclofenac (100mg) + paracetamol (325mg)", "score": 100.0},
            ],
            "normaxin": [
                {"name": "Normaxin Tablet", "brand": "NORMAXIN", "salt": "chlordiazepoxide (5mg)", "score": 100.0},
                {"name": "Normaxin RT Capsule", "brand": "NORMAXIN", "salt": "chlordiazepoxide (5mg) + clidinium (2.5mg)", "score": 100.0},
            ],
            "hexigel": [
                {"name": "Hexigel Mouth Gel", "brand": "HEXIGEL", "salt": "chlorhexidine gluconate (1% w/w)", "score": 100.0},
            ],
        }
        return catalogue.get(key, [])

    def test_multiword_crop_is_split_and_strength_filters_candidates(self):
        result = parse_line(["Lipitor 10 mg"], matcher=self.matcher)

        self.assertTrue(result["is_medicine"])
        self.assertEqual(result["read"], "Lipitor")
        self.assertEqual([c["name"] for c in result["candidates"]], ["Lipitor 10mg Tablet"])

    def test_syrup_form_excludes_tablet_candidates(self):
        result = parse_line(["Syp Calpol 250/5 4ml Q6H"], matcher=self.matcher)

        self.assertTrue(result["is_medicine"])
        self.assertEqual([c["name"] for c in result["candidates"]], ["Calpol 250mg Suspension"])

    def test_refill_instruction_cannot_become_a_medicine(self):
        result = parse_line(["Refill times"], matcher=self.matcher)

        self.assertFalse(result["is_medicine"])
        self.assertEqual(result["candidates"], [])

    def test_weak_fuzzy_candidate_is_rejected(self):
        result = parse_line(["Cimetidine 50 mg tabx TID"], matcher=self.matcher)

        self.assertFalse(result["is_medicine"])
        self.assertEqual(result["candidates"], [])

    def test_confident_ocr_and_matching_form_can_rescue_one_fuzzy_candidate(self):
        result = parse_line(["Syp OELCON 3ml TDS"], matcher=self.matcher, ocr_confidence=0.85)

        self.assertTrue(result["is_medicine"])
        self.assertEqual([c["name"] for c in result["candidates"]], ["Delcon Syrup"])

    def test_low_ocr_confidence_does_not_promote_a_wrong_syrup_neighbor(self):
        result = parse_line(["Syp Levouni 3ml TDS"], matcher=self.matcher, ocr_confidence=0.77)

        self.assertFalse(result["is_medicine"])
        self.assertEqual(result["candidates"], [])

    def test_symptom_phrase_cannot_become_a_medicine(self):
        result = parse_line(["C/o giddiness restlessness"], matcher=self.matcher)

        self.assertFalse(result["is_medicine"])
        self.assertEqual(result["candidates"], [])

    def test_handwritten_brand_alone_is_not_misread_as_active_composition(self):
        candidate = {
            "name": "Lipitor 10mg Tablet", "brand": "LIPITOR",
            "salt": "atorvastatin (10mg)", "score": 100.0,
        }
        result = decide_result({"brand_read": "Lipitor"}, [candidate])

        self.assertEqual(result["level"], "likely")
        self.assertEqual(result["medicine"]["name"], "Lipitor 10mg Tablet")

    def test_single_letter_t_prefix_maps_to_tablet_not_merged_brand(self):
        res_azee = parse_line(["T.", "Azee", "500", "days", "480"], matcher=self.matcher)
        self.assertTrue(res_azee["is_medicine"])
        self.assertEqual(res_azee["read"], "Azee")
        self.assertEqual(res_azee["candidates"][0]["name"], "Azee 500 Tablet")
        self.assertIsNone(res_azee["duration"])

        res_dolo = parse_line(["T", "Dolo", "Gso", "nos"], matcher=self.matcher)
        self.assertTrue(res_dolo["is_medicine"])
        self.assertEqual(res_dolo["read"], "Dolo")
        self.assertEqual(res_dolo["candidates"][0]["name"], "Dolo 650 Tablet")

    def test_tab_prefix_allows_capsule_product_like_pan_d(self):
        result = parse_line(["before", "of", "Tab", ".", "Pan-D", "2", "Omg", "X", "5days"], matcher=self.matcher)
        self.assertTrue(result["is_medicine"])
        self.assertEqual(result["candidates"][0]["name"], "Pan-D Capsule PR")

    def test_injection_fuzzy_top_brand_and_dose_disambiguation(self):
        result = parse_line(
            ["Injection", "Actemia", "400", "Omig", "OD", "X-2"],
            matcher=self.matcher,
            word_confidences=[0.999, 0.984, 0.908, 0.601, 0.991, 0.843],
        )
        self.assertTrue(result["is_medicine"])
        self.assertEqual([c["name"] for c in result["candidates"]], ["ACTEMRA 400 MG INJECTION"])

    def test_short_duration_and_low_conf_false_positives_are_rejected(self):
        agep_res = parse_line(["their", "agep", "of", "2", "days"], matcher=self.matcher)
        self.assertFalse(agep_res["is_medicine"])

        ocid_res = parse_line(["Arthakine", "dioxyl", "over", "O-Cid", "Capsule"], matcher=self.matcher, word_confidences=[0.498, 0.578, 0.681, 0.681, 0.75])
        self.assertFalse(ocid_res["is_medicine"])

        remdec_res = parse_line(["Adv", "Injection", "Remdec", "200", "mg", "STAT"], matcher=self.matcher)
        self.assertFalse(remdec_res["is_medicine"])

        tossrid_res = parse_line(
            ["syp", "Levouni", "3", "mL", "tos", "sd"],
            matcher=lambda t: [{"name": "Tossrid Syrup", "brand": "TOSSRID", "salt": "", "score": 83.3}] if "tos" in t.lower() else [],
            word_confidences=[0.922, 0.772, 0.842, 0.849, 0.874],
        )
        self.assertFalse(tossrid_res["is_medicine"])

    def test_long_high_confidence_unique_brand_rescue(self):
        result = parse_line(
            ["oflazestoz", "Disoprazole"],
            matcher=self.matcher,
            word_confidences=[0.833, 0.625],
        )
        self.assertTrue(result["is_medicine"])
        self.assertEqual(result["candidates"][0]["name"], "Oflazest OZ 200mg/500mg Tablet")

    def test_variant_tokens_and_exact_topical_brand_selection(self):
        z_res = parse_line(["Tablet", "Zerodol", "PT"], matcher=self.matcher)
        self.assertTrue(z_res["is_medicine"])
        self.assertEqual(z_res["candidates"][0]["name"], "Zerodol PT Tablet")

        n_res = parse_line(["Normaxin", "-RT", "0-0-1", "Rif"], matcher=self.matcher)
        self.assertTrue(n_res["is_medicine"])
        self.assertEqual(n_res["candidates"][0]["name"], "Normaxin RT Capsule")

        h_res = parse_line(["Advi", "Hexigel", "Gium", "Pair", "to"], matcher=self.matcher, word_confidences=[0.822, 0.79, 0.84, 0.73])
        self.assertTrue(h_res["is_medicine"])
        self.assertEqual(h_res["candidates"][0]["name"], "Hexigel Mouth Gel")
