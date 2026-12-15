import { useEffect, useState } from "react";

// File picker with a local preview. The preview uses an object URL that is revoked on change.
export default function ImageUploader({ file, onFileChange, disabled }) {
  const [previewUrl, setPreviewUrl] = useState(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  return (
    <div className="uploader">
      <label className="file-label">
        <span>Choose an image</span>
        <input
          type="file"
          accept="image/jpeg,image/png,image/webp,image/bmp"
          disabled={disabled}
          onChange={(e) => onFileChange(e.target.files?.[0] ?? null)}
        />
      </label>
      {previewUrl && (
        <figure className="preview">
          <img src={previewUrl} alt={`Preview of ${file.name}`} />
          <figcaption>
            {file.name} ({(file.size / 1024).toFixed(0)} KB)
          </figcaption>
        </figure>
      )}
    </div>
  );
}
