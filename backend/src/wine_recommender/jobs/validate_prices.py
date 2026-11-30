"""Flag suspicious prices for review. Never changes or deletes a price.

    python -m wine_recommender.jobs.validate_prices              # report only
    python -m wine_recommender.jobs.validate_prices --save       # also store the flags
    python -m wine_recommender.jobs.validate_prices --dismiss 123 price_conflict --note "old vintage"
    python -m wine_recommender.jobs.validate_prices --confirm 123 price_conflict --note "typo"

Dismissed flags stop affecting the wine; confirmed ones make that price unusable (it
is still kept). Rebuild the profiles afterwards: python -m wine_recommender.jobs.review_analytics
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from wine_recommender.config import ARTIFACT_DIR, DATA_DIR
from wine_recommender.pricing import rules, store


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", type=Path, default=DATA_DIR / "wines.db")
    p.add_argument("--out", type=Path, default=ARTIFACT_DIR / "audit" / "price_flags.csv")
    p.add_argument("--save", action="store_true", help="store the flags in price_flags")
    p.add_argument("--dismiss", nargs=2, metavar=("PRICE_ID", "RULE"))
    p.add_argument("--confirm", nargs=2, metavar=("PRICE_ID", "RULE"))
    p.add_argument("--note", default="")
    args = p.parse_args(argv)
    if not args.db.exists():
        p.error(f"database not found: {args.db}")
    write = args.save or args.dismiss or args.confirm
    conn = sqlite3.connect(args.db) if write else sqlite3.connect(f"file:{args.db.as_posix()}?mode=ro", uri=True)
    try:
        store.require_migrated(conn)
        for pair, status in ((args.dismiss, "dismissed"), (args.confirm, "confirmed")):
            if pair:
                if not args.note:
                    p.error("--note is required: say why")
                with conn:
                    store.decide(conn, int(pair[0]), pair[1], status, args.note)
                print(f"{pair[1]} on price {pair[0]}: {status}")
        if args.dismiss or args.confirm:
            return 0
        rows = store.load_rows(conn)
        flags = rules.validate(rows)
        if args.save:
            with conn:
                store.save_flags(conn, flags)
        active = rules.apply_decisions(flags, store.decisions(conn))
        summary = rules.summarize(rows, active)
    except (RuntimeError, ValueError) as e:
        p.error(str(e))
    finally:
        conn.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    flags.merge(rows, on="price_id").to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"{len(rows):,} prices checked")
    print("By type:", rows.price_type.value_counts().to_dict())
    for (sev, rule), n in flags.groupby(["severity", "rule"]).size().items():
        print(f"  {sev:<7}{rule:<26}{n:>7,}")
    print("Wines by historical status:", summary.hist_status.value_counts().to_dict())
    current = sum(rules.current_price(m) is not None for _, m in summary[summary.retail_price.notna()].iterrows())
    print(f"Wines with a verified current price: {current:,}")
    print("Flags stored." if args.save else "Report only: nothing stored.", "Details:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
