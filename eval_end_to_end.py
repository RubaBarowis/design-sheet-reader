"""
End-to-end test of the whole system on the photographed sample sheets.

    python eval_end_to_end.py --dir samples_test     # final test set (never used for tuning)
    python eval_end_to_end.py --dir samples          # dev set

For every sheet in samples/ the full pipeline runs (layout -> digit reading)
and each measurement is compared with samples/ground_truth.json.

Reports
    page_found          sheets where the page + 6 measurement boxes were found
    field_accuracy      measurements read exactly right (all digits + decimal point)
    empty_correct       empty boxes correctly reported as empty
    flagged_errors      of the wrong readings, how many the system itself
                        flagged "please check" (so the user would catch them)
Output: results/end_to_end_metrics.json
"""
import argparse
import json
import os

import cv2

from src.pipeline import SheetReader

ROOT = os.path.dirname(os.path.abspath(__file__))


def same(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="samples_test")
    args = ap.parse_args()
    folder = os.path.join(ROOT, args.dir)
    truth = json.load(open(os.path.join(folder, "ground_truth.json")))
    reader = SheetReader()
    pages = fields = right = empty_total = empty_right = wrong = wrong_flagged = flagged = 0
    mistakes = []
    for name, gt in truth.items():
        img = cv2.imread(os.path.join(folder, name))
        try:
            res = reader.process(img)
        except ValueError:
            continue
        if len(res["layout"]["cells"]) == 6:
            pages += 1
        for field, r in res["readings"].items():
            true = gt["measurements"].get(field)
            if true is None:
                empty_total += 1
                empty_right += r["status"] == "empty"
                continue
            fields += 1
            flagged += r["status"] == "please check"
            if same(r["text"], true):
                right += 1
            else:
                wrong += 1
                wrong_flagged += r["status"] == "please check"
                mistakes.append(dict(sheet=name, field=field, true=true, read=r["text"],
                                     confidence=round(r.get("confidence", 0), 3)))
    res = {
        "set": args.dir,
        "sheets": len(truth),
        "page_found": f"{pages}/{len(truth)}",
        "fields": fields,
        "field_accuracy": round(right / max(fields, 1), 4),
        "empty_correct": f"{empty_right}/{empty_total}",
        "wrong_readings": wrong,
        "wrong_readings_flagged_for_review": wrong_flagged,
        "total_flagged_for_review": flagged,
        "mistakes": mistakes,
    }
    json.dump(res, open(os.path.join(ROOT, "results", f"end_to_end_metrics_{args.dir}.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "mistakes"}, indent=2))
    for m in mistakes:
        print(m)


if __name__ == "__main__":
    main()
