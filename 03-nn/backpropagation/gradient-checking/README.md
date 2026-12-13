# Gradient Checking

Hand-written backpropagation is easy to get wrong: a sign, a transpose, or a missing factor will silently train a worse model. **Gradient checking** compares the analytical gradients with numerical ones from finite differences.

---

## 1. Central Difference

For each parameter $\theta_i$:

$$\frac{\partial L}{\partial \theta_i} \approx \frac{L(\theta + h\mathbf{e}_i) - L(\theta - h\mathbf{e}_i)}{2h}$$

Central differences have error $O(h^2)$, which is much smaller than the one-sided version $O(h)$.

---

## 2. Relative Error

Absolute errors depend on the scale of the gradient. A common measure is

$$\text{rel\_err} = \frac{\lVert g_{\text{analytic}} - g_{\text{numeric}} \rVert}{\lVert g_{\text{analytic}} \rVert + \lVert g_{\text{numeric}} \rVert}$$

Typical thresholds with $h = 10^{-6}$ on double precision:
- $< 10^{-7}$: correct
- $10^{-7}$ to $10^{-5}$: usually correct, check the activation
- $> 10^{-4}$: likely a bug

---

## 3. Practical Procedure

1. Use a **small** network (few neurons, few examples) so the number of checks is small.
2. Use **smooth** activations (tanh, sigmoid). ReLU is not differentiable at 0, so random inputs rarely hit that point but can still cause small errors.
3. Turn off randomness such as dropout during the check.
4. Check every parameter group: $\mathbf{W}_1, \mathbf{b}_1, \mathbf{W}_2, \mathbf{b}_2$.

Gradient checking is slow, so use it for debugging, not for training.
