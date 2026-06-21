"""
Phishing Email Detection Model
================================
A machine learning model using Scikit-learn that classifies
emails as Phishing or Safe based on textual content and URL features.

Author  : Security Tools Lab
Version : 1.0.0
"""

import re
import os
import pickle
import urllib.parse
from datetime import datetime

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule
from rich.columns import Columns
from rich.prompt import Prompt, Confirm
from rich import box

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
)
from sklearn.preprocessing import FunctionTransformer
from scipy.sparse import hstack, csr_matrix

console = Console()

MODEL_FILE = "phishing_model.pkl"

# ─── Dataset ──────────────────────────────────────────────────────────────────

DATASET = [
    # ── PHISHING ──
    ("Urgent: Your account will be suspended! Click here immediately to verify your identity and avoid account closure. https://secure-login-paypa1.tk/verify", 1),
    ("WINNER! You have been selected for a $1,000,000 lottery prize. Claim now at http://prize-winner.ml/claim before it expires!", 1),
    ("Your bank account has been compromised. Login now to secure your funds: http://bankofamerica-secure.xyz/login", 1),
    ("Dear Customer, We noticed suspicious activity. Confirm your credentials at https://amaz0n-security.net/verify or your account will be locked.", 1),
    ("FREE iPhone 15 Pro! Limited offer. Enter your details at http://free-iphone-offer.ml/get now!", 1),
    ("Alert: Unauthorized login attempt detected. Reset your password IMMEDIATELY: http://google-reset.tk/pwd", 1),
    ("Congratulations! Your PayPal account has a pending refund of $500. Claim: http://paypal-refund.xyz/claim", 1),
    ("Your Netflix subscription has expired. Update payment info now: http://netfl1x-update.ml/billing", 1),
    ("IRS TAX REFUND: You are owed $3,200. Claim your refund here: http://irs-refund-gov.ml/claim", 1),
    ("Security Alert: Your Apple ID was used to sign in. Verify now or your account will be disabled: http://apple-id-verify.tk", 1),
    ("Urgent action required! Your credit card ending in 4242 has been flagged. Confirm at http://visa-secure.ml/verify", 1),
    ("Your account password expires today. Click http://microsoft365-reset.tk/renew to avoid losing access.", 1),
    ("You have won a gift card worth $500 from Amazon! Redeem at: http://amazon-giftcard.ml/redeem", 1),
    ("FINAL WARNING: Your email will be deleted unless you verify at https://webmail-verify.xyz/confirm", 1),
    ("Dear user, a package could not be delivered. Provide your details: http://dhl-parcel.tk/track", 1),
    ("Your Dropbox files will be deleted. Login to keep them: http://dr0pbox-secure.ml/login", 1),
    ("We detected a login from Russia. Confirm it's you: http://facebook-security.xyz/confirm", 1),
    ("Claim your exclusive Bitcoin reward of 0.5 BTC at: http://bitcoin-reward.ml/claim today!", 1),
    ("Password Reset Request for your Gmail. If not you, click: http://gmail-reset.tk/cancel", 1),
    ("Your insurance renewal is overdue. Avoid penalty: http://insurance-renew.xyz/pay", 1),
    ("Click here to unsubscribe and get a FREE gift: http://unsubscribe-gift.ml/get", 1),
    ("Update your bank details to avoid service interruption: http://hsbc-update.tk/account", 1),
    ("Tax Authority: File your overdue return or face penalties: http://hmrc-tax.ml/file", 1),
    ("You have a secure message from HR. Open: http://hr-secure-msg.tk/open", 1),
    ("Verify your social security number to receive your stimulus check: http://ssa-stimulus.ml", 1),
    ("Your crypto wallet has been locked. Unlock: http://crypto-wallet-unlock.xyz/verify", 1),
    ("Invoice #INV-99283 is attached. Pay immediately: http://invoice-pay.tk/inv99283", 1),
    ("URGENT: Your email storage is full. Upgrade now: http://email-storage-upgrade.ml/now", 1),
    ("You have a pending Zelle transfer. Confirm your account: http://zelle-confirm.xyz/accept", 1),
    ("Click VERIFY NOW to keep your WhatsApp account active: http://whatsapp-verify.tk/now", 1),

    # ── SAFE ──
    ("Hi John, just following up on the project report. Can you send it over by Friday? Thanks, Sarah", 0),
    ("Your monthly bank statement is ready. Log in to your account at the official bank website to view it.", 0),
    ("Meeting reminder: Team standup at 10 AM tomorrow in Conference Room B. Please confirm attendance.", 0),
    ("Your Amazon order #112-3456789 has shipped and will arrive by Thursday. Track your package in the app.", 0),
    ("Hi, I wanted to share some notes from today's meeting. Please review and let me know if anything is missing.", 0),
    ("Quarterly performance review scheduled for next Monday at 3 PM. Please prepare your self-assessment.", 0),
    ("Your flight booking confirmation: Delhi to Mumbai, 14th June. Departure 6:40 AM. Check-in opens 24hrs before.", 0),
    ("Newsletter: This week in tech — AI regulation updates, new chip architectures, and open source highlights.", 0),
    ("Hello, please find attached the invoice for last month's services. Payment is due within 30 days.", 0),
    ("Reminder: Your library books are due next Monday. Renew online or visit your local branch.", 0),
    ("Your GitHub pull request #421 has been reviewed and approved. Ready to merge.", 0),
    ("Thanks for attending our webinar on cloud security. Here are the slides and recording link.", 0),
    ("Your prescription is ready for pickup at the pharmacy. Open Mon-Sat 9AM-6PM.", 0),
    ("Happy Birthday! Wishing you a wonderful day filled with joy. — The Team", 0),
    ("Security tip of the week: Always enable two-factor authentication on your important accounts.", 0),
    ("Your subscription to the annual plan has been renewed. Thank you for being a valued customer.", 0),
    ("Please review the attached contract and send your signed copy by end of week.", 0),
    ("Our office will be closed on Monday for a public holiday. Normal operations resume Tuesday.", 0),
    ("Hi, the client requested a few changes to the proposal. I've updated section 3 and 4, please review.", 0),
    ("Your support ticket #78234 has been resolved. Please rate your experience.", 0),
    ("Course update: New module on machine learning has been added. Start learning at your own pace.", 0),
    ("Your tax return has been filed successfully. Keep this confirmation number for your records.", 0),
    ("Board meeting minutes from 5th June are now available in the shared drive.", 0),
    ("Congratulations on your promotion! Your new title is Senior Engineer effective from July 1st.", 0),
    ("Thank you for your donation. Your contribution will help fund clean water projects worldwide.", 0),
    ("Your app has an update available. New features include dark mode and improved performance.", 0),
    ("Please complete the employee satisfaction survey by Friday. It takes about 5 minutes.", 0),
    ("Our annual report is now published. Read about our goals, achievements, and future plans.", 0),
    ("Interview scheduled for Tuesday 2 PM. You'll meet with the engineering and product teams.", 0),
    ("Your car service appointment is confirmed for Saturday at 9 AM at the service centre.", 0),
]


# ─── Feature Engineering ──────────────────────────────────────────────────────

def extract_url_features(texts):
    features = []
    for text in texts:
        urls = re.findall(r'https?://\S+', text)
        url_text = " ".join(urls) if urls else ""

        num_urls          = len(urls)
        has_suspicious_tld = int(bool(re.search(r'\.(tk|ml|xyz|gq|cf|ga|click|top|win|loan)\b', url_text, re.I)))
        has_ip_url         = int(bool(re.search(r'https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', url_text)))
        has_brand_typo     = int(bool(re.search(r'(paypa1|amaz0n|g00gle|micros0ft|netfl1x|dr0pbox|bankofamerica-secure|apple-id-verify)', url_text, re.I)))
        url_length         = len(url_text)
        has_at_in_url      = int("@" in url_text)
        has_double_slash   = int(url_text.count("//") > 1)
        num_subdomains     = max((url_text.count(".") - 1), 0)
        has_hex_chars      = int(bool(re.search(r'%[0-9a-fA-F]{2}', url_text)))

        features.append([
            num_urls, has_suspicious_tld, has_ip_url, has_brand_typo,
            url_length, has_at_in_url, has_double_slash,
            num_subdomains, has_hex_chars,
        ])
    return np.array(features, dtype=float)


def extract_text_features(texts):
    features = []
    URGENT_WORDS = ["urgent", "immediately", "verify", "suspend", "confirm",
                    "expire", "click here", "winner", "congratulations", "free",
                    "claim", "alert", "warning", "limited", "prize", "reward",
                    "locked", "compromised", "unauthorized", "penalty", "overdue"]
    for text in texts:
        t = text.lower()
        urgent_count   = sum(t.count(w) for w in URGENT_WORDS)
        has_caps       = int(bool(re.search(r'[A-Z]{4,}', text)))
        exclaim_count  = text.count("!")
        dollar_count   = text.count("$")
        word_count     = len(text.split())
        has_greet      = int(bool(re.search(r'\b(dear|hello|hi)\b', t)))
        num_digits     = sum(c.isdigit() for c in text)
        has_deadline   = int(bool(re.search(r'\b(today|expire|hours|minutes|deadline|immediately)\b', t)))

        features.append([
            urgent_count, has_caps, exclaim_count, dollar_count,
            word_count, has_greet, num_digits, has_deadline,
        ])
    return np.array(features, dtype=float)


# ─── Model ────────────────────────────────────────────────────────────────────

class PhishingDetector:
    def __init__(self):
        self.tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=3000,
            sublinear_tf=True,
            min_df=1,
        )
        self.clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight="balanced",
        )
        self.trained = False

    def _build_features(self, texts, fit=False):
        if fit:
            tfidf_matrix = self.tfidf.fit_transform(texts)
        else:
            tfidf_matrix = self.tfidf.transform(texts)
        url_feats  = csr_matrix(extract_url_features(texts))
        text_feats = csr_matrix(extract_text_features(texts))
        return hstack([tfidf_matrix, url_feats, text_feats])

    def train(self, texts, labels):
        X = self._build_features(texts, fit=True)
        self.clf.fit(X, labels)
        self.trained = True

    def predict(self, texts):
        X = self._build_features(texts, fit=False)
        return self.clf.predict(X), self.clf.predict_proba(X)

    def save(self, path=MODEL_FILE):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path=MODEL_FILE):
        with open(path, "rb") as f:
            return pickle.load(f)


# ─── Display ──────────────────────────────────────────────────────────────────

def display_banner():
    console.print()
    console.print(Panel.fit(
        "[bold cyan]🎣  Phishing Email Detection Model[/bold cyan]\n"
        "[dim]ML-powered email classifier — Scikit-learn + Random Forest[/dim]",
        border_style="cyan", padding=(1, 4),
    ))
    console.print()


def display_training_results(y_test, y_pred, cv_scores):
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    cm   = confusion_matrix(y_test, y_pred)

    console.print(Rule("[bold]Training Results[/bold]", style="cyan"))
    console.print()

    # Metric cards
    cards = [
        Panel(f"[bold green]{acc*100:.1f}%[/bold green]\n[dim]Accuracy[/dim]",  border_style="green",   width=18),
        Panel(f"[bold cyan]{prec*100:.1f}%[/bold cyan]\n[dim]Precision[/dim]",  border_style="cyan",    width=18),
        Panel(f"[bold yellow]{rec*100:.1f}%[/bold yellow]\n[dim]Recall[/dim]",  border_style="yellow",  width=18),
        Panel(f"[bold magenta]{f1*100:.1f}%[/bold magenta]\n[dim]F1 Score[/dim]",border_style="magenta",width=18),
    ]
    console.print(Columns(cards, padding=(0,1)))
    console.print()

    # Cross-validation
    cv_mean = cv_scores.mean()
    cv_std  = cv_scores.std()
    console.print(f"  [dim]Cross-validation (5-fold):[/dim]  "
                  f"[bold]{cv_mean*100:.1f}%[/bold] ± {cv_std*100:.1f}%\n")

    # Confusion matrix
    t = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold")
    t.add_column("",              width=18)
    t.add_column("Pred: Safe",    width=14, justify="center")
    t.add_column("Pred: Phishing",width=16, justify="center")
    t.add_row("Actual: Safe",     f"[green]{cm[0][0]}[/green]",  f"[red]{cm[0][1]}[/red]")
    t.add_row("Actual: Phishing", f"[red]{cm[1][0]}[/red]",      f"[green]{cm[1][1]}[/green]")
    console.print(Panel(t, title="[bold]Confusion Matrix[/bold]", border_style="bright_black"))
    console.print()


def display_prediction(text: str, label: int, proba: list):
    confidence = max(proba) * 100
    is_phishing = label == 1

    color  = "red"   if is_phishing else "green"
    icon   = "🎣"    if is_phishing else "✅"
    verdict= "PHISHING" if is_phishing else "SAFE"

    # URL indicators
    urls = re.findall(r'https?://\S+', text)
    url_info = ""
    if urls:
        url_info = "\n\n[dim]URLs detected:[/dim]\n" + "\n".join(f"  [yellow]→[/yellow] {u}" for u in urls[:3])

    # Risk indicators found
    URGENT_WORDS = ["urgent", "verify", "suspend", "claim", "winner", "free",
                    "alert", "locked", "compromised", "expire", "immediately"]
    found = [w for w in URGENT_WORDS if w in text.lower()]
    risk_info = ""
    if found:
        risk_info = f"\n\n[dim]Risk keywords:[/dim] [red]{', '.join(found)}[/red]"

    bar_len = 30
    filled  = round((confidence / 100) * bar_len)
    bar     = f"[{color}]{'█' * filled}[/{color}][dim]{'░' * (bar_len - filled)}[/dim]"

    console.print(Panel(
        f"{icon}  [bold {color}]{verdict}[/bold {color}]\n\n"
        f"Confidence  {bar}  [bold {color}]{confidence:.1f}%[/bold {color}]"
        f"{url_info}{risk_info}",
        title="[bold]Analysis Result[/bold]",
        border_style=color,
        padding=(1, 2),
    ))
    console.print()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    display_banner()

    # Train or load
    detector = PhishingDetector()
    texts  = [d[0] for d in DATASET]
    labels = [d[1] for d in DATASET]

    with console.status("[cyan]Training model on dataset...[/cyan]"):
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.25, random_state=42, stratify=labels
        )
        detector.train(texts, labels)   # train on full data
        # Evaluate on held-out split
        eval_detector = PhishingDetector()
        eval_detector.train(X_train, y_train)
        y_pred, _ = eval_detector.predict(X_test)
        # Cross-validation
        from sklearn.model_selection import StratifiedKFold
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        all_X = detector._build_features(texts, fit=False)
        cv_scores = cross_val_score(detector.clf, all_X, labels, cv=cv, scoring="accuracy")

    console.print(f"  [green]✓[/green] Model trained on {len(texts)} emails\n")
    display_training_results(y_test, y_pred, cv_scores)

    # Save model
    detector.save()
    console.print(f"  [dim]Model saved to {MODEL_FILE}[/dim]\n")

    # Interactive analysis
    while True:
        console.print("[bold]Options:[/bold]")
        console.print("  [cyan]1[/cyan]  Analyze an email (paste text)")
        console.print("  [cyan]2[/cyan]  Run demo predictions")
        console.print("  [cyan]q[/cyan]  Quit")
        console.print()

        choice = Prompt.ask("Choice", choices=["1", "2", "q"], default="1")
        console.print()

        if choice == "q":
            console.print("[dim]Goodbye. Stay phish-free! 🎣[/dim]\n")
            break

        elif choice == "1":
            console.print("[dim]Paste the email text (press Enter twice when done):[/dim]")
            lines = []
            while True:
                line = input()
                if line == "" and lines and lines[-1] == "":
                    break
                lines.append(line)
            email_text = "\n".join(lines).strip()
            if not email_text:
                console.print("[red]No text entered.[/red]\n")
                continue
            preds, probas = detector.predict([email_text])
            display_prediction(email_text, preds[0], probas[0])

        elif choice == "2":
            demos = [
                ("URGENT: Your PayPal account is suspended! Verify at http://paypal-secure.tk/verify now!", "Phishing"),
                ("Hi team, please find the Q2 report attached. Let me know if you have questions.", "Safe"),
                ("You won a FREE iPhone! Claim at http://free-iphone.ml/get before midnight!", "Phishing"),
                ("Reminder: Your dentist appointment is tomorrow at 10 AM. Reply to confirm.", "Safe"),
            ]
            console.print(Rule("[bold]Demo Predictions[/bold]", style="cyan"))
            console.print()
            for text, expected in demos:
                preds, probas = detector.predict([text])
                display_prediction(text, preds[0], probas[0])

        if choice != "q":
            if not Confirm.ask("Continue?", default=True):
                console.print("[dim]Goodbye. Stay phish-free! 🎣[/dim]\n")
                break
            console.print()


if __name__ == "__main__":
    main()
