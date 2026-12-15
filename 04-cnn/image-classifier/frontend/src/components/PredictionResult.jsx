// Shows the predicted class, the top-k list with probabilities, and the full distribution.
export default function PredictionResult({ result, topK = 3 }) {
  const top = result.top_k.slice(0, topK);
  const all = Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]);

  return (
    <section className="result" aria-live="polite">
      <h2>
        Prediction: <span className="predicted">{result.predicted_class}</span>
      </h2>
      <p>Confidence: {(result.confidence * 100).toFixed(1)}%</p>

      <h3>Top {top.length}</h3>
      <ol className="topk">
        {top.map((item) => (
          <li key={item.class}>
            <span className="label">{item.class}</span>
            <div className="bar" role="presentation">
              <div className="fill" style={{ width: `${(item.probability * 100).toFixed(1)}%` }} />
            </div>
            <span className="value">{(item.probability * 100).toFixed(1)}%</span>
          </li>
        ))}
      </ol>

      <details>
        <summary>All classes</summary>
        <table>
          <thead>
            <tr>
              <th>Class</th>
              <th>Probability</th>
            </tr>
          </thead>
          <tbody>
            {all.map(([cls, p]) => (
              <tr key={cls}>
                <td>{cls}</td>
                <td>{(p * 100).toFixed(2)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  );
}
