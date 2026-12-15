// Thin client for the FastAPI backend. The base URL can be set at build time.
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
export const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;

/** Client-side checks mirror the backend ones; the backend is still the authority. */
export function validateFile(file) {
  if (!file) return "Choose an image first.";
  if (!ACCEPTED_TYPES.includes(file.type)) {
    return `Unsupported file type "${file.type || "unknown"}". Use JPEG, PNG, WebP or BMP.`;
  }
  if (file.size === 0) return "The selected file is empty.";
  if (file.size > MAX_UPLOAD_BYTES) return "File is larger than 5 MB.";
  return null;
}

/** Send the image to POST /predict. Throws an Error with a user-readable message on failure. */
export async function predictImage(file, { baseUrl = API_BASE_URL, fetchImpl = fetch } = {}) {
  const form = new FormData();
  form.append("file", file);
  let response;
  try {
    response = await fetchImpl(`${baseUrl}/predict`, { method: "POST", body: form });
  } catch {
    throw new Error("Cannot reach the server. Is the FastAPI backend running?");
  }
  if (!response.ok) {
    let detail = `Server error (${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // body was not JSON; keep the generic message
    }
    throw new Error(detail);
  }
  return response.json();
}
