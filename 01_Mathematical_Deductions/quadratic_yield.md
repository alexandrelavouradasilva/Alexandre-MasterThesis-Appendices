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

Because the deviatoric stress vector is obtained by projecting the Cauchy stress vector $\boldsymbol{\sigma}$ via the deviatoric projector $\mathbf{P}$ ($\mathbf{s} = \mathbf{P}\boldsymbol{\sigma}$, where $\mathbf{P} = \operatorname{blkdiag}(\mathbf{P}_n, \mathbf{I}_3)$), substituting $\mathbf{s}$ yields:

$$Y^2 = \boldsymbol{\sigma}^T \mathbf{P}^T \left(B^2 \mathbf{C}^T \mathbf{C}\right) \mathbf{P}\boldsymbol{\sigma}$$

Finally, separating the normal block $\boldsymbol{\sigma}_n = [\sigma_{xx}, \sigma_{yy}, \sigma_{zz}]^T$ from the shear terms under plane-stress conditions ($\sigma_{zz} = \sigma_{xz} = \sigma_{yz} = 0$), and noting that $\mathbf{P}_n$ is symmetric ($\mathbf{P}_n^T = \mathbf{P}_n$), the yield criterion decouples into:

$$Y^2 = \boldsymbol{\sigma}_n^T \underbrace{\left(\mathbf{P}_n \mathbf{H} \mathbf{P}_n\right)}_{\mathbf{Q}_{\mathrm{eff,n}}} \boldsymbol{\sigma}_n + q_{66}\sigma_{xy}^2$$

where:

$$\mathbf{H} = B^2 \mathbf{C}_n^T \mathbf{C}_n, \qquad \mathbf{P}_n = \frac{1}{3}\begin{bmatrix} 2 & -1 & -1 \\ -1 & 2 & -1 \\ -1 & -1 & 2 \end{bmatrix}, \qquad q_{66} = 2B^2 C_{66}^2$$
