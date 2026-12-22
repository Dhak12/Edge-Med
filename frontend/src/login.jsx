import { useLayoutEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./login.css";

const EMAIL_KEY = "edgemed.rememberedEmail";
const DEMO_EMAIL = "demo@edgemed.com";
const DUPLICATE = "This email already has an account. Sign in with your password.";
const BAD_LOGIN = "Invalid email or password.";
const EMPTY_PROFILE = { name: "", phone: "", age: "" };

function readEmail() {
  try {
    return window.localStorage.getItem(EMAIL_KEY) || "";
  } catch {
    return "";
  }
}

function rememberEmail(email) {
  try {
    if (email) window.localStorage.setItem(EMAIL_KEY, email);
    else window.localStorage.removeItem(EMAIL_KEY);
  } catch {
    // Sign-in still works if saving the optional email preference is blocked.
  }
}

// Local demo only. A real deployment needs server-side access checks.
// Keep each encrypted profile in this browser, separate from Remember email.
const encode = (text) => new TextEncoder().encode(text);

function profileRecord(id, record) {
  return new Promise((resolve, reject) => {
    const request = window.indexedDB.open("EdgeMed-LocalAccounts", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("profiles");
    request.onerror = () => reject(request.error);
    request.onsuccess = () => {
      const db = request.result;
      try {
        const tx = db.transaction("profiles", record ? "readwrite" : "readonly");
        const store = tx.objectStore("profiles");
        // add() rejects a duplicate email even if two tabs register at once.
        const operation = record ? store.add(record, id) : store.get(id);
        tx.oncomplete = () => resolve(operation.result);
        tx.onabort = () => reject(tx.error || operation.error);
      } catch (error) {
        reject(error);
      } finally {
        // Existing transactions finish before the connection closes.
        db.close();
      }
    };
  });
}

async function profileKey(password, salt) {
  const material = await crypto.subtle.importKey(
    "raw", encode(password), "PBKDF2", false, ["deriveKey"]
  );
  return crypto.subtle.deriveKey(
    { name: "PBKDF2", hash: "SHA-256", iterations: 600000, salt },
    material, { name: "AES-GCM", length: 256 }, false, ["encrypt", "decrypt"]
  );
}

async function accessAccount(email, password, profile) {
  if (email === DEMO_EMAIL) {
    if (profile) return DUPLICATE;
    return password === "demo123" ? { name: "Demo User" } : BAD_LOGIN;
  }
  if (!window.crypto?.subtle || !window.indexedDB) {
    return "Open EdgeMed on localhost or HTTPS and allow site storage to use local accounts.";
  }

  const id = await crypto.subtle.digest("SHA-256", encode(email));
  const existing = await profileRecord(id);

  if (profile) {
    if (existing) return DUPLICATE;
    const salt = crypto.getRandomValues(new Uint8Array(16));
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const key = await profileKey(password, salt);
    const sealed = await crypto.subtle.encrypt(
      { name: "AES-GCM", iv, additionalData: id },
      key, encode(JSON.stringify({ ...profile, email }))
    );
    await profileRecord(id, { salt, iv, sealed });
    return { name: profile.name };
  }

  if (!existing) return BAD_LOGIN;
  const key = await profileKey(password, existing.salt);
  try {
    // The authenticated record can only be opened with the registered password.
    const bytes = await crypto.subtle.decrypt(
      { name: "AES-GCM", iv: existing.iv, additionalData: id }, key, existing.sealed
    );
    const { name } = JSON.parse(new TextDecoder().decode(bytes));
    return { name: typeof name === "string" ? name.trim() : "" };
  } catch {
    return BAD_LOGIN;
  }
}

function validateProfile({ name, phone, age }, password) {
  if (!name.trim()) return "Enter your full name.";
  const digits = phone.replace(/\D/g, "");
  if (!/^\+?[0-9 ()-]+$/.test(phone.trim()) || digits.length < 7 || digits.length > 15) {
    return "Enter a phone number with 7 to 15 digits.";
  }
  if (!Number.isInteger(Number(age)) || Number(age) < 1 || Number(age) > 120) {
    return "Enter an age from 1 to 120.";
  }
  if (password.length < 8 || !password.trim()) return "Use at least 8 characters for your password.";
  return "";
}

function FieldIcon({ type }) {
  const paths = {
    name: <><circle cx="12" cy="7" r="4" /><path d="M4 21v-1a8 6 0 0 1 16 0v1" /></>,
    email: <><rect x="2.5" y="4.5" width="19" height="15" rx="3" /><path d="m3.5 6 8.5 7 8.5-7" /></>,
    password: <><rect x="4" y="10" width="16" height="12" rx="2.5" /><path d="M7 10V7a5 5 0 0 1 10 0v3M12 15v2.5" /></>,
    phone: <path d="m7.7 3 2 4.9a1 1 0 0 1-.25 1.2l-2 1.6a15 15 0 0 0 6 6l1.6-2a1 1 0 0 1 1.2-.25l4.7 1.9a1 1 0 0 1 .7 1.1l-.4 2.5a2 2 0 0 1-2.1 1.7A19 19 0 0 1 2.4 4.9a2 2 0 0 1 1.7-2.1l2.5-.4a1 1 0 0 1 1.1.6Z" />,
    age: <><rect x="3" y="5" width="18" height="16" rx="3" /><path d="M7 3v4M17 3v4M3 10h18M8 15h2M14 15h2" /></>,
  };
  return (
    <svg className="em-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.85" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {paths[type]}
    </svg>
  );
}

function Field({ label, icon, children, ...input }) {
  const id = "em-" + input.name;
  return (
    <div className="em-control">
      <label htmlFor={id} className="em-label">{label}</label>
      <div className="em-field">
        <FieldIcon type={icon} />
        <input {...input} id={id} required />
        {children}
      </div>
    </div>
  );
}

// Keep the overview alive when the parent swaps <Login /> for the dashboard.
function openProjectOverview() {
  if (document.querySelector("dialog.em-project")) return;

  const dialog = document.createElement("dialog");
  dialog.className = "em-project";
  dialog.setAttribute("aria-labelledby", "em-project-heading");
  dialog.setAttribute("aria-describedby", "em-project-summary");
  document.body.appendChild(dialog);

  const root = createRoot(dialog);
  dialog.addEventListener("close", () => {
    root.unmount();
    dialog.remove();
  }, { once: true });
  root.render(<ProjectOverview dialog={dialog} />);
}

const imagingTypes = [
  {
    name: "Ultrasound",
    detail: "Sound wave images",
    drawing: <>
      <path d="M23 5h10l-1 15 6 7-3 5a24 24 0 0 1-14 0l-3-5 6-7z" />
      <path d="M24 20h8M12 37a30 30 0 0 0 32 0M7 43a38 38 0 0 0 42 0" />
      <path d="M28 5V2M21 26q7 2 14 0" />
    </>,
  },
  {
    name: "Mammography",
    detail: "Breast X-rays",
    drawing: <>
      <path d="M12 50h34M18 49V7h10v42M18 14h-5v22h5" />
      <path d="M28 10h14v9H28M28 29h12M28 36h17v4H28" />
      <path d="M35 22v3M32 29v-4M39 19l4 6" />
    </>,
  },
  {
    name: "MRI",
    detail: "Magnetic resonance scans",
    drawing: <>
      <rect x="5" y="5" width="46" height="39" rx="12" />
      <path d="M16 34a16 16 0 1 1 24 0M20 31a11 11 0 1 1 16 0" />
      <path d="M20 33h16l5 9H15zM21 42v8M35 42v8M18 50h20" />
    </>,
  },
  {
    name: "Histopathology",
    detail: "Microscopic tissue images",
    drawing: <>
      <path d="m16 12 8-5 12 18-8 5zM18 10l-3-4 4-3 3 5M32 28l3 4" />
      <path d="M32 19a12 12 0 0 1 3 23H20M10 50h36M15 50l5-8h15l5 8" />
      <path d="M9 35h19M18 35v7" />
      <circle cx="25" cy="22" r="4" fill="#edf6ff" />
    </>,
  },
];

function ProjectOverview({ dialog }) {
  useLayoutEffect(() => {
    if (!dialog.open) dialog.showModal();
  }, [dialog]);

  const dismiss = () => dialog.close();
  return (
    <>
      <div className="em-project-hero">
        <div className="em-project-rings" aria-hidden="true">
          <svg viewBox="0 0 176 100" fill="none" stroke="currentColor"
            strokeWidth="4" strokeLinecap="round" strokeLinejoin="round">
            <path d="M1 52h41l11-20 15 35 17-58 19 82 14-52 8 13h49" />
          </svg>
        </div>
        <button type="button" className="em-project-back" onClick={dismiss}
          aria-label="Back to dashboard" title="Back to dashboard">
          <svg viewBox="0 0 24 24" width="25" height="25" fill="none" stroke="currentColor"
            strokeWidth="2.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M20 12H4m7-7-7 7 7 7" />
          </svg>
        </button>
        <h2 id="em-project-heading">Welcome to EdgeMed</h2>
        <p id="em-project-summary">
          EdgeMed is a research project that uses AI to look for signs of breast cancer
          in four types of medical images.
        </p>
      </div>

      <div className="em-project-content">
        <ul className="em-imaging" aria-label="Supported image types">
          {imagingTypes.map(({ name, detail, drawing }) => (
            <li key={name}>
              <svg aria-hidden="true" viewBox="0 0 56 56" fill="none" stroke="currentColor"
                strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                {drawing}
              </svg>
              <div><strong>{name}</strong><span>{detail}</span></div>
            </li>
          ))}
        </ul>
        <div className="em-explanation">
          <h3>How it works</h3>
          <p>
            We built four models with MONAI and PyTorch for local image analysis.
            Choose an image type and upload a sample to run the matching model.
          </p>
          <p>
            For an ultrasound scan, you’ll see a prediction of <strong>benign</strong>,{" "}
            <strong>malignant</strong> or <strong>normal</strong> along with the model’s confidence score.
          </p>
        </div>
      </div>

      <div className="em-project-footer">
        <p>
          <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor"
            strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
            <circle cx="12" cy="12" r="9.5" /><path d="M12 11v5m0-9v.2" />
          </svg>
          For research use only
        </p>
        <button type="button" className="em-project-go" onClick={dismiss}>
          Continue to dashboard
          <svg viewBox="0 0 24 24" width="21" height="21" fill="none" stroke="currentColor"
            strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M4 12h16m-7-7 7 7-7 7" />
          </svg>
        </button>
      </div>
    </>
  );
}

export default function Login({ onLogin }) {
  const [signup, setSignup] = useState(false);
  const [profile, setProfile] = useState(EMPTY_PROFILE);
  const [email, setEmail] = useState(readEmail);
  const [remember, setRemember] = useState(Boolean(email));
  const [password, setPassword] = useState("");
  const [visible, setVisible] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState(false);
  const [busy, setBusy] = useState(false);
  const screen = useRef(null);
  const help = useRef(null);
  const overview = useRef(null);

  function switchPage(nextSignup, registeredEmail = "") {
    setSignup(nextSignup);
    setProfile(EMPTY_PROFILE);
    setPassword("");
    setVisible(false);
    setSuccess(Boolean(registeredEmail));
    setError("");
    const saved = readEmail();
    setEmail(nextSignup ? "" : registeredEmail || email.trim() || saved);
    setRemember(Boolean(saved && saved === (registeredEmail || email.trim() || saved)));
    requestAnimationFrame(() => {
      const page = screen.current;
      if (!page) return;
      page.scrollTop = 0;
      page.querySelector(registeredEmail ? "#em-password" : "#em-title")?.focus({ preventScroll: true });
    });
  }

  function changeProfile(event) {
    const { name, value } = event.target;
    setProfile((old) => ({ ...old, [name]: value }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (busy) return;
    const address = email.trim().toLowerCase();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(address)) {
      setError("Enter a valid email address.");
      return;
    }
    if (signup) {
      const message = validateProfile(profile, password);
      if (message) {
        setError(message);
        return;
      }
    }
    setError("");
    setSuccess(false);
    setBusy(true);
    let displayName = "";
    try {
      const details = signup ? {
        name: profile.name.trim(), phone: profile.phone.trim(), age: Number(profile.age),
      } : null;
      const account = await accessAccount(address, password, details);
      if (typeof account === "string") {
        setError(account);
        return;
      }
      if (!signup) displayName = account.name;
    } catch (err) {
      setError(err?.name === "ConstraintError" ? DUPLICATE :
        "Could not access local accounts. Allow site storage and try again in a regular browser window.");
      return;
    } finally {
      setBusy(false);
    }

    if (signup) {
      switchPage(false, address);
    } else {
      rememberEmail(remember ? address : "");
      setPassword("");
      setVisible(false);
      onLogin(displayName);
      openProjectOverview();
    }
  }

  return (
    <div className={signup ? "em-login em-signup" : "em-login"} ref={screen}>
      <div className="em-card">
        <div className="em-art" aria-hidden="true">
          <span className="em-arc" />
          <span className="em-orb em-orb-left" />
          <span className="em-orb em-orb-middle" />
          <span className="em-orb em-orb-right" />
        </div>
        <header className="em-welcome">
          {signup ? (
            <h1>Welcome <span>to EdgeMed</span></h1>
          ) : (
            <SignInBrand />
          )}
          <p>Explore how AI classifies breast images from ultrasound, mammography, MRI and histopathology.</p>
        </header>

        <form key={signup ? "signup" : "signin"} className="em-form"
          aria-labelledby="em-title" onSubmit={handleSubmit} aria-busy={busy}
          onChange={() => { setError(""); setSuccess(false); }}>
          <div className="em-intro">
            <h2 id="em-title" tabIndex={-1}>{signup ? "Sign up" : "Sign in"}</h2>
            <p>{signup ? "Create an EdgeMed account in this browser." : "Enter your details to access EdgeMed."}</p>
          </div>

          {success && <p className="em-success" role="status">Account created. Enter your new password to sign in.</p>}

          {signup && (
            <>
              <Field label="Full name" icon="name" name="name" type="text" autoComplete="name"
                placeholder="Your full name" maxLength={100}
                value={profile.name} onChange={changeProfile} disabled={busy} />
              <div className="em-row">
                <Field label="Phone number" icon="phone" name="phone" type="tel" autoComplete="tel"
                  placeholder="Phone number" maxLength={24}
                  value={profile.phone} onChange={changeProfile} disabled={busy} />
                <Field label="Age" icon="age" name="age" type="number" min="1" max="120" step="1"
                  placeholder="Age" inputMode="numeric" autoComplete="off"
                  value={profile.age} onChange={changeProfile} disabled={busy} />
              </div>
            </>
          )}

          <Field label="Email address" icon="email" type="email" name="email" maxLength={254}
            autoComplete={signup ? "email" : "username"} autoCapitalize="none" spellCheck={false}
            placeholder={signup ? "you@example.com" : "Email address"} disabled={busy}
            value={email} onChange={(e) => setEmail(e.target.value)} />

          <Field label={signup ? "Create password" : "Password"} icon="password"
            name="password" type={visible ? "text" : "password"} minLength={signup ? 8 : undefined}
            autoComplete={signup ? "new-password" : "current-password"} disabled={busy}
            placeholder={signup ? "At least 8 characters" : "Password"}
            value={password} onChange={(e) => setPassword(e.target.value)}>
            <button className="em-text em-show" type="button" disabled={busy}
              aria-label={visible ? "Hide password" : "Show password"}
              onClick={() => setVisible(!visible)}>
              {visible ? "Hide" : "Show"}
            </button>
          </Field>

          {!signup && (
            <div className="em-options">
              <label>
                <input type="checkbox" checked={remember} disabled={busy}
                  onChange={(e) => {
                    setRemember(e.target.checked);
                    if (!e.target.checked) rememberEmail("");
                  }} />
                Remember email
              </label>
              <button type="button" className="em-text" onClick={() => help.current.showModal()}>
                Forgot password?
              </button>
            </div>
          )}

          {error && <p className="em-error" role="alert">{error}</p>}

          <button type="submit" className="em-action em-primary" disabled={busy}>
            {signup ? (busy ? "Creating account…" : "Create account") : (busy ? "Signing in…" : "Sign in")}
          </button>

          {signup ? (
            <p className="em-switch">
              Already have an account?{" "}
              <button type="button" className="em-text" disabled={busy} onClick={() => switchPage(false)}>
                Sign in
              </button>
            </p>
          ) : (
            <>
              <div className="em-divider">or</div>
              <button type="button" className="em-action em-secondary" disabled={busy}
                onClick={() => switchPage(true)}>
                Sign up
              </button>
              <button type="button" className="em-note em-text" onClick={() => overview.current.showModal()}>
                <svg viewBox="0 0 32 18" width="29" height="18" fill="none" aria-hidden="true">
                  <path d="M1 10h7l3-7 5 13 4-11 3 5h8" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
                </svg>
                Explore EdgeMed
              </button>
            </>
          )}
        </form>
      </div>

      <dialog className="em-dialog" ref={help} aria-labelledby="em-help-title">
        <h2 id="em-help-title">Sign-in help</h2>
        <p>Use the email and password you chose at sign-up. Open the same EdgeMed address in the same browser profile where you created the account.</p>
        <p>Check your password manager for a saved login. This local demo cannot send password reset emails.</p>
        <button type="button" className="em-action em-primary" onClick={() => help.current.close()}>
          Back to sign in
        </button>
      </dialog>

      <dialog className="em-dialog" ref={overview} aria-labelledby="em-about-title">
        <h2 id="em-about-title">About EdgeMed</h2>
        <p>EdgeMed is a research project that uses MONAI and PyTorch to classify breast images.</p>
        <p>This demo stores accounts on this browser only. Use sample details and a unique demo password. For research use only.</p>
        <button type="button" className="em-action em-primary" onClick={() => overview.current.close()}>
          Back to sign in
        </button>
      </dialog>
    </div>
  );
}

// Only the sign-in heading uses these styles and local assets.
function SignInBrand() {
  return (
    <>
      <style>{signInBrandCSS}</style>
      <h1 className="em-identity">
        <small className="em-greeting">Welcome to</small>{" "}
        <strong className="em-wordmark">
          <img className="em-logo" src={signInSymbol} alt="" />
          <bdi>Edge<i>Med</i></bdi>
        </strong>
      </h1>
    </>
  );
}

const signInSymbol = "data:image/webp;base64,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";
const signInBrandCSS = `
@font-face {
  font-family: "EdgeMed Outfit";
  src: url("data:font/woff2;base64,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") format("woff2");
  font-weight: 100 900;
  font-display: swap;
}
.em-welcome h1.em-identity {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: .21em;
  margin: 0 0 .38em;
  text-transform: none;
  font: 500 clamp(38px, 3.54vw, 49px)/1.16 "Segoe UI", Arial, sans-serif;
  color: white;
  letter-spacing: normal;
}
.em-identity .em-greeting {
  font-size: .47em;
  font-weight: 500;
  letter-spacing: -.01em;
  line-height: 1.15;
}
.em-identity .em-wordmark {
  display: flex;
  align-items: center;
  gap: .29em;
  color: #fff;
  font: 690 1em/1 "EdgeMed Outfit", "Segoe UI", Arial, sans-serif;
  letter-spacing: -.044em;
  white-space: nowrap;
}
.em-wordmark .em-logo {
  flex: none;
  width: 1.25em;
  height: 1.25em;
  object-fit: contain;
  box-sizing: border-box;
  padding: .075em;
  background: white;
  border-radius: .3em;
  box-shadow: 0 .08em .4em #00357130;
}
.em-identity .em-wordmark i {
  color: #bceaff;
  font-style: normal;
}
@media (max-width: 900px) {
  .em-welcome h1.em-identity { font-size: clamp(34px, 4.5vw, 38px); }
}
@media (max-width: 735px) {
  .em-welcome h1.em-identity { font-size: clamp(28px, 8.35vw, 37px); }
  .em-identity .em-greeting { font-size: .5em; }
}`;

/*! Outfit font license
Copyright 2021 The Outfit Project Authors (https://github.com/Outfitio/Outfit-Fonts)

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
http://scripts.sil.org/OFL


-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.

*/
