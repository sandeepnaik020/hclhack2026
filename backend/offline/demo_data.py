"""SYNTHETIC demo tickets so the app runs before the real dataset is prepared.
Every row has source='synthetic-demo'. Do not report results computed on this data."""
from __future__ import annotations

import random

TAXONOMY = {
    ("Network", "VPN"): dict(app="VPN", group="Network-L2", err=["error 809", "error 691", "error 720"],
        subj=["VPN keeps disconnecting", "Cannot connect to VPN", "VPN drops every few minutes", "VPN very slow from home", "GlobalProtect VPN fails to connect"],
        body=["Since this morning the VPN drops every {n} minutes with {err}.", "I cannot connect to the VPN from home, it shows {err}.", "VPN connects but disconnects after a few minutes, {err} appears.", "GlobalProtect says {err} when I try to connect from my home Wi-Fi."],
        fix=[["Updated the VPN client to the latest approved version", "Reset the network adapter from Settings > Network > Network reset", "Restarted the laptop and reconnected to the VPN"],
             ["Switched the VPN protocol from IPSec to SSL in the client settings", "Restarted the VPN client and reconnected", "Confirmed the connection stayed stable for 30 minutes"]]),
    ("Network", "Wi-Fi"): dict(app="Wi-Fi", group="Network-L1", err=[""],
        subj=["Office Wi-Fi not working", "Wi-Fi keeps dropping", "Cannot join corporate wireless", "Wi-Fi slow on floor {floor}"],
        body=["The office Wi-Fi on floor {floor} keeps dropping my laptop.", "My laptop cannot join the corporate wireless network since today.", "Wireless connection is very slow and drops every few minutes on floor {floor}."],
        fix=[["Removed the saved corporate Wi-Fi profile and joined the network again", "Updated the wireless network driver", "Restarted the laptop and verified the connection"],
             ["Reset the network adapter and renewed the IP address with ipconfig /renew", "Reconnected to the corporate wireless network"]]),
    ("Network", "DNS"): dict(app="", group="Network-L2", err=["DNS_PROBE_FINISHED_NXDOMAIN", ""],
        subj=["Internal sites not loading", "Cannot resolve intranet address", "Websites fail with DNS error"],
        body=["Internal websites do not load and the browser shows {err}.", "I cannot open the intranet, name cannot be resolved.", "Some internal sites fail to load with a DNS error since this morning."],
        fix=[["Flushed the DNS cache with ipconfig /flushdns", "Set the network adapter to obtain DNS automatically", "Reopened the browser and confirmed internal sites load"]]),
    ("Access & Identity", "Account locked"): dict(app="Active Directory", group="IAM-L1", err=[""],
        subj=["Account locked after password change", "Locked out of my account", "Account keeps getting locked"],
        body=["After changing my password yesterday my account gets locked every hour.", "I am locked out of my laptop and email after a password change.", "My account keeps locking even though I type the right password."],
        fix=[["Unlocked the account in Active Directory", "Removed old saved passwords from Credential Manager on the laptop", "Removed and re-added the mail account on the mobile phone with the new password"]]),
    ("Access & Identity", "Password reset"): dict(app="Active Directory", group="IAM-L1", err=[""],
        subj=["Forgot my password", "Password expired", "Need a password reset"],
        body=["I forgot my password and cannot sign in to my laptop.", "My password expired and the reset page does not accept the new one.", "Please reset my password, I cannot log in."],
        fix=[["Verified the user identity through the service desk process", "Reset the password in Active Directory and set change at next logon", "Confirmed the user signed in with the new password"]]),
    ("Access & Identity", "MFA"): dict(app="Active Directory", group="IAM-L1", err=[""],
        subj=["MFA prompt not received", "Authenticator not working", "Cannot approve sign-in request"],
        body=["The authenticator app does not receive the push notification when I log in.", "My new phone does not get MFA prompts.", "I cannot approve the sign-in request, no MFA prompt appears."],
        fix=[["Re-registered the MFA device in the security info page", "Synced the phone time automatically", "Tested a sign-in and confirmed the push notification arrives"]]),
    ("Email & Collaboration", "Outlook"): dict(app="Outlook", group="Messaging-L1", err=["0x80040115", ""],
        subj=["Outlook keeps asking for password", "Outlook not syncing", "Outlook disconnected", "Outlook crashes on start"],
        body=["Outlook keeps asking for my password, webmail works fine.", "Outlook shows disconnected and emails are not syncing, error {err}.", "Outlook crashes every time I open it since the update."],
        fix=[["Cleared the cached Outlook credentials in Credential Manager", "Recreated the Outlook mail profile from Control Panel > Mail", "Restarted Outlook and confirmed mail syncs"],
             ["Started Outlook in safe mode and disabled the faulty add-in", "Repaired the Office installation from Apps and Features", "Restarted Outlook and verified it opens normally"]]),
    ("Email & Collaboration", "Teams"): dict(app="Teams", group="Messaging-L1", err=[""],
        subj=["Teams calls dropping", "Teams not loading", "No audio in Teams meetings"],
        body=["Teams meetings disconnect after a few minutes.", "Teams shows a blank screen and does not load.", "Nobody can hear me in Teams meetings."],
        fix=[["Cleared the Teams cache folder", "Updated the Teams client to the latest version", "Selected the correct audio device in Teams settings and tested a call"]]),
    ("Email & Collaboration", "Shared mailbox"): dict(app="Outlook", group="Messaging-L2", err=[""],
        subj=["Cannot access shared mailbox", "Shared mailbox missing in Outlook"],
        body=["The shared mailbox disappeared from my Outlook.", "I cannot open the team shared mailbox, access denied."],
        fix=[["Checked the user has full access permission on the shared mailbox", "Granted full access permission in the Exchange admin center", "Restarted Outlook so the mailbox is added automatically"]]),
    ("Hardware", "Printer"): dict(app="Printer", group="Desktop-L1", err=[""],
        subj=["Printer offline", "Cannot print to floor printer", "Print jobs stuck in queue"],
        body=["The shared printer on floor {floor} shows offline.", "My print jobs stay stuck in the queue.", "Cannot print anything to the floor {floor} printer."],
        fix=[["Restarted the print spooler service on the print server", "Cleared the stuck jobs from the print queue", "Removed and re-added the printer on the laptop"]]),
    ("Hardware", "Laptop"): dict(app="", group="Desktop-L1", err=[""],
        subj=["Laptop very slow", "Laptop not starting", "Laptop overheating"],
        body=["My laptop is very slow since the last update.", "The laptop does not start, only a black screen.", "Laptop fan is loud and it gets very hot."],
        fix=[["Ran Windows Update and installed pending updates", "Ran a disk cleanup and removed temporary files", "Restarted the laptop and checked performance"],
             ["Performed a hard reset by holding the power button for 30 seconds", "Connected the charger and started the laptop again"]]),
    ("Hardware", "Docking station"): dict(app="", group="Desktop-L1", err=[""],
        subj=["Monitors not detected on dock", "Docking station not working"],
        body=["External monitors are not detected when I use the docking station.", "The docking station does not charge the laptop or show screens."],
        fix=[["Updated the docking station firmware and display driver", "Reconnected the docking station cable", "Verified both monitors are detected in display settings"]]),
    ("Application", "ERP"): dict(app="SAP", group="SAP-Basis", err=["ORA-12541", "ORA-01017"],
        subj=["SAP login fails", "SAP shows database error", "Cannot open SAP transactions"],
        body=["SAP shows {err} when I try to log in.", "SAP gives {err} for all transactions.", "Cannot open SAP, the error {err} appears."],
        fix=[["Restarted the Oracle listener on the database host", "Checked listener.ora configuration", "Confirmed users can log in to SAP"]]),
    ("Application", "CRM"): dict(app="CRM", group="Apps-L2", err=[""],
        subj=["CRM page not loading", "CRM report missing data", "Cannot save records in CRM"],
        body=["The CRM page keeps loading and never opens.", "The CRM sales report shows no data for this month.", "I cannot save customer records in the CRM."],
        fix=[["Cleared the browser cache and cookies for the CRM site", "Signed out and signed in to the CRM again", "Checked the CRM role has edit permission"]]),
    ("Application", "Database"): dict(app="Database", group="DBA-L2", err=["timeout expired", ""],
        subj=["Database query timeout", "Report database slow"],
        body=["Queries to the reporting database fail with {err}.", "The report database is very slow since yesterday."],
        fix=[["Checked the database server CPU and memory usage", "Rebuilt the fragmented indexes on the reporting tables", "Re-ran the report and confirmed normal speed"]]),
    ("Security", "Phishing"): dict(app="Outlook", group="SOC", err=[""],
        subj=["Suspicious email received", "Possible phishing email", "Clicked a link in a strange email"],
        body=["I received an email asking me to confirm my password, it looks like phishing.", "I clicked a link in a strange email before I noticed it was suspicious."],
        fix=[["Reported the email with the Report Phishing button", "Reset the user password and revoked active sessions", "Scanned the laptop with the endpoint protection tool"]]),
    ("Security", "Malware"): dict(app="", group="SOC", err=[""],
        subj=["Antivirus alert on laptop", "Possible malware infection"],
        body=["The antivirus shows a threat detected alert on my laptop.", "Pop-ups keep appearing and the laptop behaves strangely."],
        fix=[["Isolated the laptop from the network", "Ran a full scan with the endpoint protection tool", "Removed the detected threat and restored the laptop to the network"]]),
}

NOT_FIX = ["Could you please share the exact error message and when it started?",
           "Thank you for reaching out. Can you confirm which device you are using?"]
NAMES = ["priya.n", "rahul.k", "anita.s", "john.d", "meera.p", "arjun.v"]
IMPACT_HIGH = ["The whole team is affected.", "All users on floor {floor} are affected.", "This is an outage for our department."]
IMPACT_LOW = ["Only my laptop is affected.", "It is not urgent.", "I can work around it for now."]
KB = [
    ("KB001", "Reset network adapter (Windows)", "Network", "Open Settings > Network & Internet > Network reset. Restart the laptop. Reconnect to the VPN or Wi-Fi."),
    ("KB002", "Change VPN protocol to SSL", "Network", "Open the VPN client settings. Change the protocol from IPSec to SSL. Restart the VPN client and reconnect."),
    ("KB003", "Flush DNS cache", "Network", "Open a command prompt. Run ipconfig /flushdns. Reopen the browser."),
    ("KB004", "Unlock an account and clear cached credentials", "Access & Identity", "Unlock the account in Active Directory. Remove saved passwords from Credential Manager. Update the password on mobile mail apps."),
    ("KB005", "Re-register an MFA device", "Access & Identity", "Open the security info page. Remove the old device and add the new phone. Sync the phone time and test a sign-in."),
    ("KB006", "Recreate the Outlook profile", "Email & Collaboration", "Open Control Panel > Mail > Show Profiles. Add a new profile and set it as default. Restart Outlook."),
    ("KB007", "Clear the Teams cache", "Email & Collaboration", "Quit Teams. Delete the contents of the Teams cache folder. Start Teams again."),
    ("KB008", "Fix stuck print jobs", "Hardware", "Restart the print spooler service. Clear the print queue. Remove and re-add the printer."),
    ("KB009", "Restart the Oracle listener", "Application", "Log in to the database host. Restart the Oracle listener. Check listener.ora and test the connection."),
    ("KB010", "Report a phishing email", "Security", "Use the Report Phishing button in Outlook. Do not click links. If you clicked a link, reset your password."),
]


def generate(n: int = 600, seed: int = 7):
    rnd = random.Random(seed)
    keys = list(TAXONOMY)
    rows = []
    for i in range(n):
        cat, sub = rnd.choice(keys)
        t = TAXONOMY[(cat, sub)]
        fill = dict(n=rnd.choice([5, 10, 15]), err=rnd.choice(t["err"]) or "an error", floor=rnd.randint(1, 6))
        subject = rnd.choice(t["subj"]).format(**fill)
        body = rnd.choice(t["body"]).format(**fill)
        high = rnd.random() < 0.25
        body += " " + rnd.choice(IMPACT_HIGH if high else IMPACT_LOW).format(**fill)
        if rnd.random() < 0.12:
            body += f" You can reach me at +91 98{rnd.randint(100, 999)} {rnd.randint(10000, 99999)} or {rnd.choice(NAMES)}@contoso.com."
        priority = "High" if high else rnd.choices(["Medium", "Low"], [0.6, 0.4])[0]
        ttype = ("Request" if sub in ("Password reset", "Shared mailbox") else
                 rnd.choices(["Incident", "Problem", "Change"], [0.8, 0.15, 0.05])[0])
        if rnd.random() < 0.08:
            answer, is_fix = rnd.choice(NOT_FIX), 0
        else:
            answer, is_fix = ". ".join(rnd.choice(t["fix"])) + ". Issue resolved.", 1
        rows.append(dict(subject=subject, body=body, answer=answer, category=cat, subcategory=sub, priority=priority,
                         type=ttype, application=t["app"], assignment_group=t["group"], is_fix=is_fix,
                         restricted=1 if cat == "Security" else 0, source="synthetic-demo"))
    kb = [dict(kb_id=k, title=title, category=c, body=b) for k, title, c, b in KB]
    return rows, kb
