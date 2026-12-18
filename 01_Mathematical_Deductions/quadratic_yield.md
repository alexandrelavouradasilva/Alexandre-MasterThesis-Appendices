# Deduction of Equation: Quadratic Equivalent Yield Stress

Recalling the macroscopic CPB'06 yield condition:

$$B \left[ \left(\left|\Sigma_{1}\right|-k\Sigma_{1}\right)^a + \left(\left|\Sigma_{2}\right|-k\Sigma_{2}\right)^a + \left(\left|\Sigma_{3}\right|-k\Sigma_{3}\right)^a \right]^{\frac{1}{a}} = Y$$

where $\Sigma_1, \Sigma_2, \Sigma_3$ are the principal values (eigenvalues) of the symmetric transformed stress tensor $\boldsymbol{\Sigma}$.

For the specific case where the homogeneity exponent is $a=2$ and the strength differential parameter is disabled ($k=0$), the yield condition simplifies to:

$$Y = B \sqrt{\Sigma_1^2 + \Sigma_2^2 + \Sigma_3^2}$$

Squaring both sides yields:

$$Y^2 = B^2 \left(\Sigma_1^2 + \Sigma_2^2 + \Sigma_3^2\right)$$

Because $\boldsymbol{\Sigma}$ is a symmetric second-order tensor, the sum of its squared eigenvalues is invariant under orthogonal coordinate transformations and equals its squared Frobenius norm:

$$\Sigma_1^2 + \Sigma_2^2 + \Sigma_3^2 = \operatorname{tr}(\boldsymbol{\Sigma}^2) = \Sigma_{xx}^2 + \Sigma_{yy}^2 + \Sigma_{zz}^2 + 2\Sigma_{xy}^2 + 2\Sigma_{xz}^2 + 2\Sigma_{yz}^2$$

Adopting the isometric Kelvin–Mandel vector notation (scaling the shear components by $\sqrt{2}$ so that inner products are preserved), the transformed stress vector and the deviatoric stress vector are written as:

$$\boldsymbol{\Sigma}_{\mathrm{vec}} = \left[\Sigma_{xx},\; \Sigma_{yy},\; \Sigma_{zz},\; \sqrt{2}\Sigma_{yz},\; \sqrt{2}\Sigma_{xz},\; \sqrt{2}\Sigma_{xy}\right]^T$$

$$\mathbf{s} = \left[s_{xx},\; s_{yy},\; s_{zz},\; \sqrt{2}s_{yz},\; \sqrt{2}s_{xz},\; \sqrt{2}s_{xy}\right]^T$$

In this representation, $\Sigma_1^2 + \Sigma_2^2 + \Sigma_3^2 = \boldsymbol{\Sigma}_{\mathrm{vec}}^T \boldsymbol{\Sigma}_{\mathrm{vec}}$. Since the linear transformation acts on the deviatoric stress tensor via the fourth-order orthotropic matrix $\mathbf{C}$ (i.e., $\boldsymbol{\Sigma}_{\mathrm{vec}} = \mathbf{C}\mathbf{s}$), the quadratic term expands to:

$$\boldsymbol{\Sigma}_{\mathrm{vec}}^T \boldsymbol{\Sigma}_{\mathrm{vec}} = (\mathbf{C}\mathbf{s})^T (\mathbf{C}\mathbf{s}) = \mathbf{s}^T \mathbf{C}^T \mathbf{C} \mathbf{s}$$

Substituting this back into the squared yield condition gives the quadratic form in terms of deviatoric stresses:

$$Y^2 = \mathbf{s}^T \left(B^2 \mathbf{C}^T \mathbf{C}\right) \mathbf{s}$$


