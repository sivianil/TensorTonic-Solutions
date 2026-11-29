f(x) = 1/(1 + exp(-x))

f'(x) = f(x)*(1 - f(x))

For large +ve inputs, exp(-x) becomes 0 then f(x) -&gt; 1

For large -ve inputs, exp(-x) becomes inf, denominator 1 + exp(-x) approaches zero then f(x) -&gt; 0

Vanishing gradient problem: grad largest at zero and shrinks when moving away from zero