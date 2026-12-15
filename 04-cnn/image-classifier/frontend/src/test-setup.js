import "@testing-library/jest-dom/vitest";

// jsdom does not implement object URLs; the image preview needs them.
if (!URL.createObjectURL) {
  URL.createObjectURL = () => "blob:preview-test";
}
if (!URL.revokeObjectURL) {
  URL.revokeObjectURL = () => {};
}
