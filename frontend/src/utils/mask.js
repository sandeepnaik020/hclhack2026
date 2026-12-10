// Hide personal data in text: emails, IP addresses and phone numbers.
// The backend must do this for L1 users; the mock uses it to act like the backend.

const EMAIL = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g;
const IPV4 = /\b(?:\d{1,3}\.){3}\d{1,3}\b/g;
// A run of digits, spaces and dashes (optionally starting with +), not glued to letters,
// so error codes like 0x80070005 or ticket IDs like INC100245 are left alone.
const PHONE = /(?<![\w.])\+?\d[\d\s-]{5,}\d(?![\w.])/g;

export function maskSensitive(text) {
  if (text === null || text === undefined) return "";
  return String(text)
    .replace(EMAIL, "[EMAIL]")
    .replace(IPV4, "[IP]")
    .replace(PHONE, (m) => {
      if (/^\d{4}-\d{2}-\d{2}$/.test(m.trim())) return m; // a date like 2026-10-02, not a phone
      return (m.match(/\d/g) || []).length >= 7 ? "[PHONE]" : m;
    });
}
