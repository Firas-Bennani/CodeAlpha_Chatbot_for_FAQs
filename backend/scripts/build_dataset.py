"""Build the unified FAQ corpus at ``backend/data/faqs.json``.

The script tries three public datasets via :mod:`huggingface_hub`:

* ``Andyrasika/Ecommerce_FAQ`` (JSON)
* ``MakTek/Customer_support_faqs_dataset`` (JSON)
* ``bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset`` (CSV,
  sampled to 1,500 rows)

Each record is normalized, categorized with keyword heuristics, and
deduplicated. A curated in-tree fallback corpus guarantees the bot
always has a usable dataset even if HuggingFace is unreachable.
"""
from __future__ import annotations

import csv
import json
import logging
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable

# Allow `python scripts/build_dataset.py` execution from anywhere.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.data_loader import save_faqs  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("build_dataset")


# --------------------------------------------------------------------------- #
# Categorization
# --------------------------------------------------------------------------- #
CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "orders": (
        "order", "purchase", "cart", "checkout", "place an order",
        "cancel", "modify order", "invoice", "receipt",
    ),
    "shipping": (
        "ship", "shipping", "delivery", "deliver", "tracking", "track",
        "courier", "carrier", "address", "international", "package",
        "parcel", "freight", "eta",
    ),
    "returns": (
        "return", "refund", "exchange", "send back", "rma", "warranty",
        "damaged", "wrong item", "missing item", "broken",
    ),
    "payments": (
        "payment", "pay", "credit card", "debit", "paypal", "apple pay",
        "google pay", "klarna", "afterpay", "charge", "billing",
        "invoice", "fee", "currency", "transaction",
    ),
    "account": (
        "account", "login", "log in", "sign in", "sign up", "register",
        "password", "email address", "profile", "delete my account",
        "username", "two factor", "2fa", "verify",
    ),
    "products": (
        "product", "item", "stock", "in stock", "out of stock",
        "size", "sizing", "color", "material", "review", "spec",
        "specification", "compatibility", "availability",
    ),
    "promotions": (
        "promo", "promotion", "coupon", "discount", "voucher", "code",
        "sale", "offer", "deal", "gift card", "loyalty", "reward",
        "referral",
    ),
}


def categorize(question: str) -> str:
    """Return the best-matching category for ``question``."""
    lowered = question.lower()
    scores: dict[str, int] = {}
    for cat, keywords in CATEGORY_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in lowered)
        if hits:
            scores[cat] = hits
    if not scores:
        return "general"
    return max(scores.items(), key=lambda x: x[1])[0]


# --------------------------------------------------------------------------- #
# Normalization & dedup helpers
# --------------------------------------------------------------------------- #
_PUNCT_RE = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    """ASCII-fold, strip HTML, collapse whitespace.

    Em/en dashes and smart quotes are mapped to ASCII equivalents so the
    final answer text stays readable instead of being silently dropped.
    """
    if not text:
        return ""
    # Preserve common typographic characters before ASCII-folding.
    text = text.translate({
        0x2013: ord("-"),  # en dash
        0x2014: ord("-"),  # em dash
        0x2018: ord("'"), 0x2019: ord("'"),  # curly singles
        0x201C: ord('"'), 0x201D: ord('"'),  # curly doubles
        0x2026: ord("."),  # ellipsis collapses to "."
    })
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"<[^>]+>", " ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _dedup_key(question: str) -> str:
    """Canonical key used to drop near-duplicate questions."""
    lowered = question.lower()
    lowered = _PUNCT_RE.sub(" ", lowered)
    tokens = sorted(t for t in lowered.split() if t)
    return " ".join(tokens)


def _is_quality(question: str, answer: str) -> bool:
    """Filter out empty, ultra-short, or templated junk records."""
    if not question or not answer:
        return False
    if len(question) < 8 or len(answer) < 15:
        return False
    if len(question) > 280 or len(answer) > 1200:
        return False
    # Reject obvious slot placeholders left in some datasets.
    if "{{" in answer or "{{" in question:
        return False
    return True


# --------------------------------------------------------------------------- #
# HuggingFace source loaders (each returns a list of {question, answer, source})
# --------------------------------------------------------------------------- #
def _try_hf_download(repo_id: str, filename: str) -> Path | None:
    try:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            cache_dir=str(config.RAW_DIR),
        )
        return Path(local)
    except Exception as exc:  # noqa: BLE001
        logger.warning("HuggingFace download failed for %s/%s: %s", repo_id, filename, exc)
        return None


def load_andyrasika() -> list[dict]:
    """Pull Andyrasika/Ecommerce_FAQ."""
    path = _try_hf_download("Andyrasika/Ecommerce_FAQ", "Ecommerce_FAQ_Chatbot_dataset.json")
    if not path:
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        rows = raw.get("questions") if isinstance(raw, dict) else raw
        records = []
        for row in rows or []:
            q = _normalize_text(row.get("question", ""))
            a = _normalize_text(row.get("answer", ""))
            if _is_quality(q, a):
                records.append({"question": q, "answer": a, "source": "ecommerce_faq"})
        logger.info("Loaded %d records from Andyrasika/Ecommerce_FAQ", len(records))
        return records
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to parse Andyrasika dataset: %s", exc)
        return []


def load_maktek() -> list[dict]:
    """Pull MakTek/Customer_support_faqs_dataset."""
    for filename in ("customer_support_faqs.json", "faqs.json", "data.json"):
        path = _try_hf_download("MakTek/Customer_support_faqs_dataset", filename)
        if path:
            break
    else:
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        rows = raw if isinstance(raw, list) else raw.get("data", [])
        records = []
        for row in rows:
            q = _normalize_text(row.get("question") or row.get("query") or "")
            a = _normalize_text(row.get("answer") or row.get("response") or "")
            if _is_quality(q, a):
                records.append({"question": q, "answer": a, "source": "customer_support"})
        logger.info("Loaded %d records from MakTek dataset", len(records))
        return records
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to parse MakTek dataset: %s", exc)
        return []


def load_bitext(sample_limit: int = 1500) -> list[dict]:
    """Pull bitext retail/e-commerce dataset (CSV)."""
    for filename in (
        "bitext-retail-ecommerce-llm-chatbot-training-dataset.csv",
        "Bitext-retail-ecommerce-llm-chatbot-training-dataset.csv",
    ):
        path = _try_hf_download(
            "bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset",
            filename,
        )
        if path:
            break
    else:
        return []
    try:
        records: list[dict] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for i, row in enumerate(reader):
                if i >= sample_limit:
                    break
                q = _normalize_text(row.get("instruction") or row.get("utterance") or "")
                a = _normalize_text(row.get("response") or row.get("answer") or "")
                if _is_quality(q, a):
                    records.append({"question": q, "answer": a, "source": "bitext_retail"})
        logger.info("Loaded %d records from Bitext retail dataset", len(records))
        return records
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to parse Bitext dataset: %s", exc)
        return []


# --------------------------------------------------------------------------- #
# Curated fallback corpus — guarantees the chatbot is useful offline.
# --------------------------------------------------------------------------- #
CURATED: tuple[tuple[str, str], ...] = (
    # orders
    ("How do I place an order on NovaShop?",
     "Add items to your cart, click the cart icon, and follow the checkout steps. You'll need a NovaShop account and a valid payment method to complete the purchase."),
    ("Can I modify my order after placing it?",
     "You can edit your order within 30 minutes of checkout from the 'My Orders' page. After that window the order is locked for fulfillment."),
    ("How do I cancel an order?",
     "Open 'My Orders', select the order, and tap 'Cancel'. Orders that have already shipped cannot be cancelled — return them after delivery instead."),
    ("Where can I find my order history?",
     "All past orders live under 'My Orders' in your account menu. You can filter by date, status, or category."),
    ("How do I get a copy of my invoice?",
     "Open the order in 'My Orders' and choose 'Download invoice (PDF)'. Invoices are also emailed once an order ships."),
    ("Can I place an order without creating an account?",
     "Yes — guest checkout is available, but you'll need to create an account to track shipments and request returns later."),
    ("How do I order an out-of-stock item?",
     "Tap 'Notify me when available' on the product page. We'll email you the moment it's restocked."),
    ("Can I buy a product as a gift?",
     "At checkout, toggle 'This is a gift'. You can add a personal note and ship to a different address with prices hidden."),
    ("Is bulk or wholesale ordering available?",
     "For orders above 50 units, contact wholesale@novashop.com for negotiated pricing and a dedicated account manager."),
    ("I received an order confirmation by mistake — what now?",
     "If you didn't place the order, change your password immediately and contact support so we can flag the transaction for review."),
    ("Can I combine two orders into one shipment?",
     "Only if both orders were placed within the same 30-minute editing window. Otherwise they ship separately."),
    ("How do I split an order across multiple addresses?",
     "Add each item to your cart, then on the shipping step click 'Send to multiple addresses' and assign each item to a destination."),

    # shipping
    ("How can I track my order?",
     "Open 'My Orders' and click the order to see live tracking. We'll also email you a tracking link as soon as the package leaves our warehouse."),
    ("Where is my package?",
     "The most up-to-date status is on the tracking page linked in your shipping email. If tracking hasn't updated in 48 hours, contact support."),
    ("How long does shipping take?",
     "Standard delivery is 3–5 business days. Express is 1–2 business days. International orders typically arrive in 7–14 business days."),
    ("Do you ship internationally?",
     "Yes — we ship to over 90 countries. Available destinations and rates are shown on the checkout page once you enter your address."),
    ("How much does shipping cost?",
     "Standard shipping is free on orders over $50 in the US. Otherwise rates are calculated at checkout based on weight and destination."),
    ("Can I change my shipping address after ordering?",
     "Yes, if the order hasn't shipped yet. Open the order in 'My Orders' and tap 'Edit address'. Once a label is printed, the address is locked."),
    ("What shipping carriers do you use?",
     "Domestic orders ship via UPS, FedEx, or USPS depending on weight. International orders use DHL Express."),
    ("Do you offer same-day delivery?",
     "Same-day delivery is available in select metropolitan areas. The option will appear at checkout if your address qualifies."),
    ("My tracking hasn't updated in days — what should I do?",
     "Carriers sometimes skip scans in transit. If there's been no movement for 4+ business days, contact support and we'll open a trace."),
    ("Will I have to pay customs or import duties?",
     "International customers are responsible for any customs fees imposed by their country. The carrier will contact you if duties apply."),
    ("Can I pick up my order in store?",
     "Yes — choose 'Store pickup' at checkout. You'll get an email when your order is ready, typically within 2 hours."),
    ("Can I ship to a P.O. box?",
     "Standard shipping works for P.O. boxes via USPS. Express and same-day services require a street address."),
    ("What happens if I'm not home when delivery arrives?",
     "Most carriers leave the package in a safe location or attempt redelivery the next business day. Check your tracking page for instructions."),
    ("How do I expedite my shipping?",
     "Within the first 30 minutes after checkout you can upgrade to Express from 'My Orders'. After that the order is in fulfillment."),

    # returns
    ("What is your return policy?",
     "Most items can be returned within 30 days of delivery for a full refund. Items must be unworn, unwashed, and in original packaging."),
    ("How do I return an item?",
     "Go to 'My Orders', select the order, and click 'Start a return'. We'll email a prepaid shipping label and instructions."),
    ("I want to send something back — how do I start?",
     "Open the order under 'My Orders' and pick 'Start a return'. Choose a reason, print the prepaid label, and drop the package off at any carrier point."),
    ("How long do refunds take?",
     "Once we receive the return, refunds are processed within 3–5 business days. It may take an additional 5–10 days to appear on your statement."),
    ("Can I exchange an item instead of returning it?",
     "Yes — choose 'Exchange' instead of 'Return' when starting the process. We'll ship the replacement as soon as we scan the returned package."),
    ("My item arrived damaged. What should I do?",
     "We're sorry about that. Open 'My Orders', start a return, and select 'Arrived damaged'. Attach a photo and we'll send a replacement immediately."),
    ("Are returns free?",
     "Yes — domestic returns are free using the prepaid label we provide. International return shipping is paid by the customer unless the item is defective."),
    ("Can I return a sale or clearance item?",
     "Items marked 'Final Sale' cannot be returned. All other sale items follow the standard 30-day return policy."),
    ("Do I need the original packaging to return?",
     "Original packaging is preferred but not required for most items. Electronics and beauty products must include the original sealed packaging."),
    ("I received the wrong item — how do I fix this?",
     "Start a return and select 'Received wrong item'. We'll send the correct product immediately and provide a prepaid label for the original."),
    ("Can I return a gift?",
     "Yes — use the gift receipt number on the packing slip to start a return. Refunds are issued as store credit to the gift recipient."),
    ("Where do I drop off my return?",
     "Any UPS, FedEx, or USPS location accepts our prepaid labels. You can also schedule a free home pickup from the return confirmation page."),
    ("How long do I have to return an item?",
     "30 days from delivery for most items, 14 days for electronics, and 365 days for unopened gift cards."),
    ("Can I cancel a return after starting it?",
     "Yes — open 'My Returns' and click 'Cancel return' as long as the package hasn't been scanned by the carrier."),

    # payments
    ("What payment methods do you accept?",
     "We accept Visa, Mastercard, American Express, Discover, PayPal, Apple Pay, Google Pay, Klarna, and NovaShop gift cards."),
    ("Do you take Apple Pay?",
     "Yes — Apple Pay is available at checkout on iOS devices and on supported browsers."),
    ("Do you accept Google Pay?",
     "Yes, Google Pay is available at checkout on Android devices and supported browsers."),
    ("Can I pay in installments?",
     "Yes — Klarna and Afterpay are offered at checkout for orders between $35 and $1,000."),
    ("Why was my payment declined?",
     "Declines are usually caused by insufficient funds, an expired card, or your bank flagging the transaction. Try another payment method or contact your bank."),
    ("Is my payment information secure?",
     "Yes — all transactions are encrypted with TLS 1.3 and processed by PCI-DSS compliant providers. We never store full card numbers."),
    ("When will I be charged for my order?",
     "Your card is authorized at checkout and charged when the order ships. Pre-orders are charged on the day they leave the warehouse."),
    ("Can I change my payment method after ordering?",
     "Within the 30-minute editing window you can switch payment methods from 'My Orders'. After that the original method stays on file."),
    ("Do you charge sales tax?",
     "Sales tax is applied where required by law and is calculated automatically at checkout based on your shipping address."),
    ("Can I pay with multiple cards?",
     "You can combine a gift card with one payment method, but two credit cards on a single order isn't supported."),
    ("How do I use a NovaShop gift card?",
     "At checkout, enter the 16-digit code in the 'Gift card or store credit' field. The balance applies before tax and shipping."),
    ("Are there any hidden fees?",
     "No hidden fees — the price you see at checkout is the price you pay. International customers may owe customs duties separately."),
    ("Can I get a receipt for my purchase?",
     "Your order confirmation email is a valid receipt. A formal PDF invoice is available from 'My Orders' after the order ships."),
    ("Do you accept cryptocurrency?",
     "Not at this time. We're evaluating crypto payments and will announce support if it's added."),

    # account
    ("How do I create an account?",
     "Click 'Sign up' in the top-right corner, enter your email and a password, and verify your address via the link we email you."),
    ("I forgot my password — how do I reset it?",
     "On the sign-in page click 'Forgot password' and enter your email. We'll send a reset link valid for 30 minutes."),
    ("How do I change my email address?",
     "Open 'Account settings', edit your email, and confirm the change via the verification link we send to both your old and new addresses."),
    ("How do I delete my account?",
     "Email privacy@novashop.com from the address on file. We'll delete your account within 30 days, in line with our privacy policy."),
    ("Can I change my username?",
     "Yes — open 'Account settings' and edit your display name. Note that the username on past reviews stays unchanged."),
    ("How do I enable two-factor authentication?",
     "Go to 'Account settings' → 'Security' → 'Two-factor authentication' and choose either an authenticator app or SMS codes."),
    ("Why am I not receiving emails from NovaShop?",
     "Check your spam folder and add hello@novashop.com to your contacts. If emails are still missing, verify your address in account settings."),
    ("Is there a NovaShop mobile app?",
     "Yes — search 'NovaShop' on the Apple App Store or Google Play. The app supports order tracking, returns, and push notifications."),
    ("How do I update my shipping address?",
     "In 'Account settings' → 'Addresses' you can add, edit, or remove any saved address. Changes apply to future orders only."),
    ("Can I have multiple shipping addresses on file?",
     "Yes — save as many addresses as you like under 'Account settings' → 'Addresses' and pick one at checkout."),
    ("How do I unsubscribe from marketing emails?",
     "Click 'Unsubscribe' at the bottom of any marketing email, or toggle 'Marketing emails' off in 'Account settings' → 'Notifications'."),
    ("My account has been locked — what should I do?",
     "Accounts are locked after too many failed sign-in attempts. Reset your password to unlock, or contact support if the lock persists."),

    # products
    ("How do I check if a product is in stock?",
     "Stock is shown on each product page in real time. If an item is out of stock, tap 'Notify me' for an email when it returns."),
    ("Are product reviews verified?",
     "Yes — only customers who purchased the item can leave a star rating and review. Verified reviews carry a small checkmark."),
    ("Can I see size charts?",
     "Every apparel product page has a 'Size guide' link with measurements in both inches and centimeters."),
    ("Do you sell genuine branded products?",
     "Yes — every item we sell is sourced directly from the brand or an authorized distributor. We do not stock third-party resellers."),
    ("How accurate are product colors in photos?",
     "We photograph in calibrated lighting, but screen colors vary. The colour swatches in the product page reflect the actual fabric."),
    ("Can I request a product that you don't carry?",
     "Email product-request@novashop.com with the brand and model. We review requests weekly and respond with sourcing options."),
    ("Where can I find product specifications?",
     "Specs live in the 'Details' tab on each product page. Downloadable PDF spec sheets are linked there for electronics."),
    ("Is there a warranty on products?",
     "Most electronics come with a one-year manufacturer warranty. Warranty terms are listed in the 'Details' tab of each product page."),
    ("Can I see what's compatible with my purchase?",
     "Open the 'Compatibility' tab on the product page, or use the filter sidebar to narrow accessories to your specific model."),
    ("How do I leave a product review?",
     "After an order is delivered you'll get a review request email. You can also submit a review from 'My Orders' once delivery is confirmed."),

    # promotions
    ("My coupon isn't working — what should I do?",
     "Check that the code is spelled correctly, isn't expired, and your cart meets the minimum spend. If it still fails, contact support and we'll honor it manually."),
    ("How do I apply a promo code?",
     "On the cart page, enter the code in the 'Promo code' field and tap 'Apply'. The discount appears on the order summary before payment."),
    ("Can I use multiple coupons on the same order?",
     "Only one promo code can be applied per order. Gift cards and store credit stack on top of promo codes."),
    ("Do you offer a student discount?",
     "Yes — verify your student status at checkout via Student Beans for 10% off most items."),
    ("Do you offer a military or first responder discount?",
     "Yes — verify through ID.me at checkout to receive a 15% off code, valid on most items."),
    ("How do I sign up for NovaShop Rewards?",
     "Join from the 'Rewards' tab in your account. Earn 1 point per dollar; redeem 100 points for $5 off any order."),
    ("When do new sales start?",
     "Major sales align with seasonal launches and holidays. Subscribe to our newsletter to be first in line for early access."),
    ("Can I price-match another retailer?",
     "We price-match against a curated list of authorized retailers. Email price-match@novashop.com with a link and we'll review within 24 hours."),
    ("Did I miss a promotion — can I still get the discount?",
     "If the sale ended within the last 24 hours and your order was placed during it, contact support and we'll usually honor the price."),
    ("How do referral credits work?",
     "Share your unique referral link from 'Rewards'. When a friend places their first order, you both get $10 in store credit."),

    # general
    ("How do I contact customer support?",
     "Chat with Nova right here, email hello@novashop.com, or call 1-800-NOVA-SHOP weekdays 8am–8pm ET."),
    ("What are your support hours?",
     "Live chat is available 24/7. Phone support runs weekdays 8am–8pm ET and weekends 10am–6pm ET."),
    ("Is NovaShop a real company?",
     "NovaShop is a demonstration brand used by this portfolio project. The chatbot, copy, and UI are crafted to showcase a realistic retail support experience."),
    ("Where are you headquartered?",
     "Our (fictional) head office is in Brooklyn, NY, with fulfillment centers in Reno, NV and Rotterdam, NL."),
    ("Do you have a physical store?",
     "Yes — flagship stores are in New York, Los Angeles, Chicago, London, and Tokyo. Use the store locator on our site for hours and directions."),
    ("How do I report a bug on the website?",
     "Email bugs@novashop.com with a screenshot and the page URL. We triage reports within one business day."),
    ("Are you hiring?",
     "Yes — open roles are listed at novashop.com/careers. We hire across engineering, design, retail, and operations."),
    ("How do you handle my personal data?",
     "Our privacy policy at novashop.com/privacy explains exactly what we collect, why, and how to request deletion or export."),
    ("Is NovaShop environmentally responsible?",
     "We use recyclable packaging on 95% of orders, offset shipping emissions, and publish an annual sustainability report at novashop.com/impact."),
    ("Do you accept media or PR inquiries?",
     "Email press@novashop.com. We typically respond to verified outlets within two business days."),
    ("How do influencers partner with NovaShop?",
     "Apply through our creator portal at novashop.com/creators. We review new applications every Friday."),
    ("Can I talk to a human agent?",
     "Absolutely — type 'talk to a human' here, and I'll transfer you to a live agent during support hours."),
)


def load_curated() -> list[dict]:
    """Return the in-tree fallback corpus."""
    records = []
    for q, a in CURATED:
        q_norm = _normalize_text(q)
        a_norm = _normalize_text(a)
        if _is_quality(q_norm, a_norm):
            records.append({"question": q_norm, "answer": a_norm, "source": "curated"})
    logger.info("Loaded %d curated fallback FAQs", len(records))
    return records


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def merge_and_dedupe(*sources: Iterable[dict]) -> list[dict]:
    """Concatenate sources, dedupe by canonical question, assign ids."""
    seen: dict[str, dict] = {}
    for src in sources:
        for row in src:
            key = _dedup_key(row["question"])
            if not key or key in seen:
                continue
            row["category"] = categorize(row["question"])
            seen[key] = row

    merged = list(seen.values())
    merged.sort(key=lambda r: (r["category"], r["question"]))
    for i, row in enumerate(merged, start=1):
        row["id"] = f"faq_{i:04d}"
    # Reorder keys for cleaner JSON output.
    ordered = [
        {
            "id": r["id"],
            "question": r["question"],
            "answer": r["answer"],
            "category": r["category"],
            "source": r["source"],
        }
        for r in merged
    ]
    return ordered


def main() -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    sources = [
        load_curated(),
        load_andyrasika(),
        load_maktek(),
        load_bitext(),
    ]
    records = merge_and_dedupe(*sources)
    save_faqs(records)

    by_cat: dict[str, int] = {}
    by_src: dict[str, int] = {}
    for r in records:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1

    logger.info("=" * 60)
    logger.info("Final dataset: %d FAQs", len(records))
    logger.info("By category: %s", dict(sorted(by_cat.items())))
    logger.info("By source:   %s", dict(sorted(by_src.items())))
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
