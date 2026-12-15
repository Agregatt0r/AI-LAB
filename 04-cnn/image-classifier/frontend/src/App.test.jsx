import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { cleanup, render, screen, fireEvent, waitFor } from "@testing-library/react";
import App from "./App";
import { validateFile } from "./api";

const RESULT = {
  predicted_class: "cat",
  confidence: 0.7,
  top_k: [
    { class: "cat", probability: 0.7 },
    { class: "dog", probability: 0.2 },
    { class: "frog", probability: 0.1 },
  ],
  probabilities: { airplane: 0, automobile: 0, bird: 0, cat: 0.7, deer: 0, dog: 0.2, frog: 0.1, horse: 0, ship: 0, truck: 0 },
  filename: "x.png",
};

function pngFile(name = "x.png", size = 100) {
  const file = new File(["x".repeat(size)], name, { type: "image/png" });
  return file;
}

describe("validateFile", () => {
  it("rejects missing, empty, wrong-type and too-large files", () => {
    expect(validateFile(null)).toMatch(/Choose/);
    expect(validateFile(new File([], "a.png", { type: "image/png" }))).toMatch(/empty/);
    expect(validateFile(new File(["a"], "a.gif", { type: "image/gif" }))).toMatch(/Unsupported/);
    const big = new File(["a"], "big.png", { type: "image/png" });
    Object.defineProperty(big, "size", { value: 6 * 1024 * 1024 });
    expect(validateFile(big)).toMatch(/larger than 5 MB/);
  });

  it("accepts a valid png", () => {
    expect(validateFile(pngFile())).toBeNull();
  });
});

describe("App", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
  });

  it("disables the button until a file is chosen", () => {
    render(<App />);
    expect(screen.getByRole("button", { name: /classify/i })).toBeDisabled();
  });

  it("shows the predicted class and top-k after a successful call", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({ ok: true, json: async () => RESULT });
    const { container } = render(<App />);
    const input = container.querySelector('input[type="file"]');
    fireEvent.change(input, { target: { files: [pngFile()] } });
    fireEvent.click(screen.getByRole("button", { name: /classify/i }));

    expect(await screen.findByText("cat", { selector: ".predicted" })).toBeInTheDocument();
    expect(screen.getByText("70.0%")).toBeInTheDocument();
    const topList = document.querySelector(".topk");
    expect(topList).toHaveTextContent("dog");
    expect(topList.querySelectorAll("li")).toHaveLength(3);
    expect(globalThis.fetch).toHaveBeenCalledTimes(1);
  });

  it("shows the server's error detail", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: false, status: 415,
      json: async () => ({ detail: "unsupported type 'image/gif'" }),
    });
    const { container } = render(<App />);
    fireEvent.change(container.querySelector('input[type="file"]'), { target: { files: [pngFile()] } });
    fireEvent.click(screen.getByRole("button", { name: /classify/i }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("unsupported type"));
  });

  it("shows a network error when the backend is unreachable", async () => {
    globalThis.fetch = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const { container } = render(<App />);
    fireEvent.change(container.querySelector('input[type="file"]'), { target: { files: [pngFile()] } });
    fireEvent.click(screen.getByRole("button", { name: /classify/i }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/Cannot reach the server/));
  });
});
