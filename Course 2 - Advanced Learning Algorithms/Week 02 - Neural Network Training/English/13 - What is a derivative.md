# What is a derivative

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 13 of 15 (8 min, optional) — Arabic version: [[13 - What is a derivative - عربي]]

## Derivative = the multiplier on a tiny nudge (optional)

Backpropagation computes derivatives of the cost; these optional videos build the intuition. Simplified cost: $J(w)=w^2$, ignore $b$.

At $w=3$: $J=9$. Nudge $w$ up by $\epsilon=0.001$ to $3.001$: $J=9.006001$, up by about $0.006 = 6\epsilon$. So

$$\frac{\partial J}{\partial w} = 6 \quad\text{at } w=3$$

meaning: $w$ up by a tiny $\epsilon$ ⇒ $J$ up by roughly $6\epsilon$. The smaller $\epsilon$, the more exact the ratio. Same check at other points: $w=2 \Rightarrow$ derivative $4$; $w=-3 \Rightarrow$ derivative $-6$ ($J$ goes *down* by $6\epsilon$). Calculus compresses this into a formula: for $J(w)=w^2$, $\frac{dJ}{dw}=2w$ — check: $2(3)=6$, $2(2)=4$, $2(-3)=-6$. Geometrically, the derivative is the slope of the tangent line touching $J(w)$ at that point.

The chart below plots $J(w)=w^2$ with tangent lines at $w=-3, 2, 3$.

![](../Charts/chart-derivative.png)

More examples at $w=2$ (SymPy can compute these: `sympy.diff`):

| $J(w)$ | derivative | at $w=2$ |
|---|---|---|
| $w^2$ | $2w$ | 4 |
| $w^3$ | $3w^2$ | 12 |
| $w$ | $1$ | 1 |
| $1/w$ | $-1/w^2$ | $-0.25$ |

Why gradient descent cares: small derivative ⇒ changing $w_j$ barely changes $J$, so take a small step; large derivative ⇒ a tiny change moves $J$ a lot, so step bigger. The update $w_j \leftarrow w_j - \alpha\,\partial J/\partial w_j$ does exactly that.

Notation: $\frac{d}{dw}J(w)$ for one variable, $\frac{\partial}{\partial w_i}J$ (partial derivative) for many. This course uses the partial notation everywhere, since $J$ almost always has many parameters.

## Try it yourself

1. For $J(w)=w^2$ at $w=5$, what is the derivative? Verify with $\epsilon=0.001$.
2. Derivative is $-6$: if $w$ increases by $\epsilon$, what happens to $J$?

## Links

- Previous: [[12 - Additional Layer Types]]
- Next: [[14 - Computation graph]]
