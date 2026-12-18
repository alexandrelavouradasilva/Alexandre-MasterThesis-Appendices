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

Since the deviatoric stress vector is obtained by projecting the Cauchy stress vector $\boldsymbol{\sigma}$ via the deviatoric projection matrix $\mathbf{P}$ (i.e., $\mathbf{s} = \mathbf{P}\boldsymbol{\sigma}$), substituting $\mathbf{s}$ yields:

$$
Y^2 = \boldsymbol{\sigma}^T \mathbf{P}^T \left(B^2 \mathbf{C}^T \mathbf{C}\right) \mathbf{P}\boldsymbol{\sigma}
$$

Finally, separating the normal stress components from the in-plane shear component under plane-stress conditions (and noting that the normal projection matrix is symmetric), the yield criterion decouples into:

$$
Y^2 = \boldsymbol{\sigma}_n^T \underbrace{\left(\mathbf{P}_n \mathbf{H} \mathbf{P}_n\right)}_{\mathbf{Q}_{\mathrm{eff,n}}} \boldsymbol{\sigma}_n + q_{66}\sigma_{xy}^2
$$

where:

$$
\mathbf{H} = B^2 \mathbf{C}_n^T \mathbf{C}_n, \qquad \mathbf{P}_n = \frac{1}{3}\begin{bmatrix} 2 & -1 & -1 \\ -1 & 2 & -1 \\ -1 & -1 & 2 \end{bmatrix}, \qquad q_{66} = 2B^2 C_{66}^2
$$


