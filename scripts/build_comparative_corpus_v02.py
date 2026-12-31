import csv
import json
import os
import re
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(ROOT, "comparative_corpus")
IIIF_DIR = os.path.join(CORPUS_DIR, "iiif")
META_DIR = os.path.join(CORPUS_DIR, "metadata")
SAMPLES_DIR = os.path.join(CORPUS_DIR, "samples")


def fetch_url(url, timeout=12):
    req = urllib.request.Request(url, headers={"User-Agent": "VoynichComparativeCorpus/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def head_url(url, timeout=8):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "VoynichComparativeCorpus/0.2"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return 0


def extract_label(val):
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        for k in ("en", "none", "it", "fr"):
            if k in val and val[k]:
                return val[k][0] if isinstance(val[k], list) else str(val[k])
        for v in val.values():
            if v:
                return v[0] if isinstance(v, list) else str(v)
    return ""


def parse_manifest_canvases(ms_id, data):
    rows = []
    # IIIF v2
    if "sequences" in data and data["sequences"]:
        canvases = data["sequences"][0].get("canvases", [])
        for idx, c in enumerate(canvases):
            cid = c.get("@id", "")
            lbl = extract_label(c.get("label", ""))
            w, h = c.get("width", ""), c.get("height", "")
            svc, img_url = "", ""
            imgs = c.get("images", [])
            if imgs:
                res = imgs[0].get("resource", {})
                img_url = res.get("@id", "")
                s = res.get("service", {})
                if isinstance(s, list) and s:
                    s = s[0]
                if isinstance(s, dict):
                    svc = s.get("@id", "")
            rows.append({
                "manuscript_id": ms_id,
                "iiif_version": "v2",
                "canvas_index": idx,
                "canvas_id": cid,
                "label": lbl,
                "width": w,
                "height": h,
                "image_service_id": svc,
                "image_url": img_url,
            })
    # IIIF v3
    elif "items" in data:
        for idx, c in enumerate(data.get("items", [])):
            cid = c.get("id", "")
            lbl = extract_label(c.get("label", ""))
            w, h = c.get("width", ""), c.get("height", "")
            svc, img_url = "", ""
            try:
                body = c["items"][0]["items"][0]["body"]
                img_url = body.get("id", "")
                svcs = body.get("service", [])
                if isinstance(svcs, list) and svcs:
                    svc = svcs[0].get("id", svcs[0].get("@id", ""))
                elif isinstance(svcs, dict):
                    svc = svcs.get("id", svcs.get("@id", ""))
            except (KeyError, IndexError, TypeError):
                pass
            rows.append({
                "manuscript_id": ms_id,
                "iiif_version": "v3",
                "canvas_index": idx,
                "canvas_id": cid,
                "label": lbl,
                "width": w,
                "height": h,
                "image_service_id": svc,
                "image_url": img_url,
            })
    return rows


def main():
    os.makedirs(IIIF_DIR, exist_ok=True)
    with open(os.path.join(META_DIR, "manuscripts.csv"), newline="", encoding="utf-8-sig") as f:
        ms_rows = list(csv.DictReader(f))

    all_canvases = []
    status_summary = []

    for row in ms_rows:
        ms_id = row["id"]
        m_url = row["iiif_manifest_url"].strip()
        if not m_url:
            status_summary.append((ms_id, "no_manifest_url", 0, 0))
            continue
        try:
            code, raw = fetch_url(m_url, timeout=15)
            data = json.loads(raw)
            out_path = os.path.join(IIIF_DIR, f"{ms_id}.json")
            with open(out_path, "w", encoding="utf-8") as out_f:
                json.dump(data, out_f)
            c_rows = parse_manifest_canvases(ms_id, data)
            all_canvases.extend(c_rows)
            sample_img_code = 0
            if c_rows and c_rows[0]["image_url"]:
                sample_img_code = head_url(c_rows[0]["image_url"])
                if sample_img_code == 405 and c_rows[0]["image_service_id"]:
                    sample_img_code = head_url(c_rows[0]["image_service_id"] + "/info.json")
            status_summary.append((ms_id, f"http_{code}", len(c_rows), sample_img_code))
        except Exception as e:
            status_summary.append((ms_id, f"error:{type(e).__name__}", 0, 0))

    canv_path = os.path.join(META_DIR, "canvases.csv")
    fields = ["manuscript_id", "iiif_version", "canvas_index", "canvas_id", "label", "width", "height", "image_service_id", "image_url"]
    with open(canv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_canvases)

    # Update access_register.tsv with live verified results
    reg_rows = []
    for ms_id, m_st, n_c, img_st in status_summary:
        reg_rows.append({
            "manuscript_id": ms_id,
            "manifest_status": m_st,
            "canvas_count": n_c,
            "sample_image_http": img_st,
        })
    reg_path = os.path.join(META_DIR, "access_register_verified.tsv")
    with open(reg_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["manuscript_id", "manifest_status", "canvas_count", "sample_image_http"], delimiter="\t")
        w.writeheader()
        w.writerows(reg_rows)

    print("=== CORPUS IIIF EXTRACTION SUMMARY ===")
    for item in status_summary:
        print(f"  {item[0]:16s} | manifest={item[1]:22s} | canvases={item[2]:4d} | sample_img_http={item[3]}")
    print("Total canvases extracted:", len(all_canvases))


if __name__ == "__main__":
    main()
