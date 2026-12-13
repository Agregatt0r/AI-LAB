# Derivative

A **derivative** $f'(x)$ is the instantaneous rate of change of $f$ at $x$. Geometrically, it is the slope of the tangent line at that point.

$$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

---

## 1. Basic Rules

| Function | Derivative |
|---|---|
| $x^n$ | $n x^{n-1}$ |
| $e^x$ | $e^x$ |
| $\ln x$ | $\frac{1}{x}$ |
| $\sigma(x) = \frac{1}{1+e^{-x}}$ | $\sigma(x)(1-\sigma(x))$ |

---

## 2. Manual Examples

For $f(x) = x^3$: $f'(x) = 3x^2$, so $f'(2) = 12$.

For $f(x) = 3x^2 + 2x$: $f'(x) = 6x + 2$, so $f'(1) = 8$.

---

## 3. Meaning for Learning

If $f'(x) < 0$, increasing $x$ decreases $f$. If the loss $L(w)$ has $\frac{dL}{dw} = -4$, then increasing $w$ by a small amount reduces the loss, so gradient descent moves $w$ upward.

---

## 4. Numerical Check

The central difference $\frac{f(x+h) - f(x-h)}{2h}$ approximates $f'(x)$ with error $O(h^2)$. With $h = 10^{-6}$, the result matches the analytical derivative to about 6 decimal places in double precision. See `practice.py`.
