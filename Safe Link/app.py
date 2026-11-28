
from flask import Flask, render_template, request
import pandas as pd
import joblib
import re
from urllib.parse import urlparse

app = Flask(__name__)

# Load the trained model
MODEL_PATH = (
    r"C:\Users\adity\OneDrive\Desktop\tejas"
    r"\FINAL DON\FINAL DON\model.pkl"
)

model_data = joblib.load(MODEL_PATH)
model = model_data["model"]
features = model_data["features"]


def get_url_features(url):
    original_url = url.strip()

    if not re.match(r"^https?://", original_url, re.I):
        url = "http://" + original_url
    else:
        url = original_url

    parsed = urlparse(url)
    domain = (parsed.hostname or "").lower()
    path = parsed.path
    full_url = url.lower()

    domain_without_www = (
        domain[4:] if domain.startswith("www.") else domain
    )

    result = {}

    # 1. IP address
    result["UsingIP"] = (
        1 if re.match(
            r"^(?:\d{1,3}\.){3}\d{1,3}$",
            domain_without_www
        ) else -1
    )

    # 2. URL length
    if len(original_url) < 54:
        result["LongURL"] = -1
    elif len(original_url) >= 75:
        result["LongURL"] = 1
    else:
        result["LongURL"] = 0

    # 3. Shortened URL
    shortened_services = [
        "bit.ly", "tinyurl.com", "goo.gl", "t.co",
        "ow.ly", "is.gd", "buff.ly", "cutt.ly",
        "rb.gy", "shorturl.at"
    ]

    result["ShortURL"] = (
        1 if domain in shortened_services else -1
    )

    # 4. Special symbols
    result["Symbol@"] = 1 if "@" in original_url else -1

    result["Redirecting//"] = (
        1 if "//" in re.sub(
            r"^https?://", "", original_url, count=1,
            flags=re.I
        ) else -1
    )

    # 5. Hyphen in domain
    result["PrefixSuffix-"] = (
        1 if "-" in domain_without_www else -1
    )

    # 6. Subdomains
    subdomain_count = max(
        len(domain_without_www.split(".")) - 2, 0
    )

    if subdomain_count == 0:
        result["SubDomains"] = -1
    elif subdomain_count == 1:
        result["SubDomains"] = 0
    else:
        result["SubDomains"] = 1

    # 7. HTTPS
    result["HTTPS"] = (
        1 if parsed.scheme.lower() == "https" else -1
    )

    result["DomainRegLen"] = 0
    result["Favicon"] = 0

    # 8. Non-standard port
    try:
        port = parsed.port
    except ValueError:
        port = None

    result["NonStdPort"] = (
        1 if port is not None and port not in [80, 443]
        else -1
    )

    result["HTTPSDomainURL"] = (
        1 if (
            parsed.scheme.lower() == "https"
            and "https" in domain_without_www
        ) else -1
    )

    # Features not available from URL text alone
    result["RequestURL"] = 0
    result["AnchorURL"] = 0
    result["LinksInScriptTags"] = 0
    result["ServerFormHandler"] = 0

    result["InfoEmail"] = (
        1 if (
            "mailto:" in full_url
            or "email" in full_url
            or "contact" in full_url
        ) else -1
    )

    result["AbnormalURL"] = (
        1 if not domain or "@" in original_url else -1
    )

    result["WebsiteForwarding"] = 0
    result["StatusBarCust"] = -1
    result["DisableRightClick"] = -1
    result["UsingPopupWindow"] = -1
    result["IframeRedirection"] = -1
    result["AgeofDomain"] = 0
    result["DNSRecording"] = 0
    result["WebsiteTraffic"] = 0
    result["PageRank"] = 0
    result["GoogleIndex"] = 0
    result["LinksPointingToPage"] = 0
    result["StatsReport"] = 0

    return result


def explain_url(url, url_features, prediction):
    reasons = []

    checks = {
        "UsingIP": (
            1,
            "The URL uses an IP address instead of a domain name."
        ),
        "LongURL": (
            1,
            "The URL is unusually long."
        ),
        "ShortURL": (
            1,
            "The URL uses a URL-shortening service."
        ),
        "Symbol@": (
            1,
            "The URL contains an @ symbol."
        ),
        "Redirecting//": (
            1,
            "The URL contains a suspicious redirection pattern."
        ),
        "PrefixSuffix-": (
            1,
            "The domain contains a hyphen."
        ),
        "SubDomains": (
            1,
            "The URL contains multiple subdomains."
        ),
        "NonStdPort": (
            1,
            "The URL uses a non-standard network port."
        ),
        "AbnormalURL": (
            1,
            "The URL has an abnormal structure."
        )
    }

    for feature, (expected_value, message) in checks.items():
        if url_features.get(feature) == expected_value:
            reasons.append(message)

    if url_features.get("HTTPS") == -1:
        reasons.append("The URL does not use HTTPS.")

    if not reasons:
        if prediction == 1:
            reasons.append(
                "The model classified this URL as phishing."
            )
        else:
            reasons.append(
                "No listed suspicious URL indicators were detected."
            )

    return reasons


def calculate_risk(url_features, phishing_probability):
    # Probability must correspond to the phishing class
    risk = phishing_probability * 100

    suspicious_features = [
        "UsingIP",
        "LongURL",
        "ShortURL",
        "Symbol@",
        "Redirecting//",
        "PrefixSuffix-",
        "SubDomains",
        "NonStdPort",
        "AbnormalURL"
    ]

    count = sum(
        1 for feature in suspicious_features
        if url_features.get(feature) == 1
    )

    if url_features.get("HTTPS") == -1:
        count += 1

    risk = min(100, risk + count * 3)

    return round(risk, 1)


def get_phishing_probability(input_data):
    probabilities = model.predict_proba(input_data)[0]

    # Correctly identify the phishing class if model classes are 0/1.
    classes = list(model.classes_)

    if 1 in classes:
        phishing_index = classes.index(1)
    else:
        # If class 1 is absent, do not assume another class is phishing.
        raise ValueError(
            "The trained model does not contain phishing class 1. "
            "Check your dataset label encoding."
        )

    return float(probabilities[phishing_index])


def is_demo_url(url):
    if not re.match(r"^https?://", url, re.I):
        url = "http://" + url

    hostname = (urlparse(url).hostname or "").lower()

    # Demo-only domains; no live website is contacted.
    return hostname.endswith(".example.test")


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    reasons = []
    safety_advice = []
    url = ""
    risk = 0
    demo_mode = False

    if request.method == "POST":
        url = request.form.get("url", "").strip()

        if url:
            try:
                url_features = get_url_features(url)

                data = [
                    url_features.get(feature, 0)
                    for feature in features
                ]

                input_data = pd.DataFrame(
                    [data],
                    columns=features
                )

                prediction = int(model.predict(input_data)[0])

                phishing_probability = get_phishing_probability(
                    input_data
                )

                risk = calculate_risk(
                    url_features,
                    phishing_probability
                )

                reasons = explain_url(
                    url, url_features, prediction
                )

                # Explicit demo-only override for reserved test domains
                if is_demo_url(url):
                    risk = 95.0
                    result = "High Risk (Demo)"
                    demo_mode = True

                    reasons.insert(
                        0,
                        "SIMULATED RESULT: 95% risk is shown "
                        "for this educational demo URL. "
                        "It is not the model's prediction."
                    )

                    safety_advice = [
                        "This is a simulated phishing-awareness result.",
                        "Do not enter real passwords or OTPs on suspicious sites.",
                        "Check the domain before opening a website.",
                        "Use your organization's approved security reporting process."
                    ]

                elif prediction == 1:
                    result = "Phishing"

                    safety_advice = [
                        "Do not enter your password or OTP.",
                        "Do not enter banking or card information.",
                        "Avoid downloading unknown files.",
                        "Verify the domain before continuing.",
                        "Verify unexpected links with the sender.",
                        "Open important websites using their official address."
                    ]

                else:
                    result = "Legitimate"

                    safety_advice = [
                        "Verify the domain before entering sensitive information.",
                        "Never share passwords or OTPs unnecessarily.",
                        "Keep your browser and security software updated.",
                        "Avoid downloading unknown files."
                    ]

            except Exception as e:
                result = "Error"
                reasons = [
                    "Unable to analyze this URL.",
                    str(e)
                ]

    return render_template(
        "index.html",
        result=result,
        reasons=reasons,
        safety_advice=safety_advice,
        url=url,
        risk=risk,
        demo_mode=demo_mode
    )


if __name__ == "__main__":
    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )