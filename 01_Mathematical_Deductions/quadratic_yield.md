# Deduction of Equation: Quadratic Equivalent Yield Stress

Recalling the macroscopic CPB'06 yield condition:

$$
B \left[ \left(|\Sigma_{1}|-k\Sigma_{1}\right)^a + \left(|\Sigma_{2}|-k\Sigma_{2}\right)^a + \left(|\Sigma_{3}|-k\Sigma_{3}\right)^a \right]^{\frac{1}{a}} = Y
$$

For the specific case where the homogeneity exponent is $a=2$ and the strength differential parameter is disabled ($k=0$), the equivalent yield stress simplifies to:

$$
Y = B \sqrt{\Sigma_1^2 + \Sigma_2^2 + \Sigma_3^2}
$$

Squaring both sides yields:

$$
Y^2 = B^2 \left(\Sigma_1^2 + \Sigma_2^2 + \Sigma_3^2\right)
$$

In vector notation, the sum of the squared transformed stresses can be represented as the dot product $\boldsymbol{\Sigma}^T \boldsymbol{\Sigma}$. Given that the transformed stress vector $\boldsymbol{\Sigma}$ is defined by the linear transformation of the deviatoric stress vector $\mathbf{s}$ via the constitutive matrix $\mathbf{C}$ (i.e., $\boldsymbol{\Sigma} = \mathbf{C}\mathbf{s}$), the quadratic term expands to:

$$
\boldsymbol{\Sigma}^T \boldsymbol{\Sigma} = (\mathbf{C}\mathbf{s})^T (\mathbf{C}\mathbf{s}) = \mathbf{s}^T \mathbf{C}^T \mathbf{C} \mathbf{s}
$$

Substituting this expansion back into the yield function reveals the quadratic form in terms of deviatoric stresses:

$$
Y^2 = \mathbf{s}^T \left(B^2 \mathbf{C}^T \mathbf{C}\right) \mathbf{s}
$$


