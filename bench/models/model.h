/* What every model of the comparison offers in C. One library for each model, made by `Case.library()`.

   M y' = f(t, y, p), where M is diagonal with 0 or 1. Every function only reads what it is given and writes to its last
   argument, so many threads can call them at once. Nothing is allocated, nothing is kept.

   Sparse matrices are by columns: column j has the rows rows[starts[j]] to rows[starts[j + 1] - 1], counted from 0 and sorted.
   Their values come in the same order. The pattern of the Jacobian has the whole diagonal, also where it is always 0. */
#ifndef BENCH_MODEL_H
#define BENCH_MODEL_H
#include <stdint.h>

int32_t model_states(void);
int32_t model_parameters(void);
int32_t model_jac_entries(void);
int32_t model_dfdp_entries(void);

const int32_t *model_jac_starts(void);    /* states + 1 */
const int32_t *model_jac_rows(void);
const int32_t *model_dfdp_starts(void);   /* parameters + 1 */
const int32_t *model_dfdp_rows(void);
const double *model_mass(void);           /* states: 1 for y' = f, 0 for 0 = f */

/* The first state, and its derivative by the parameters: a full matrix by columns, states x parameters. */
void model_start(const double *p, double *y);
void model_start_dp(const double *p, double *dy);

void model_rhs(double t, const double *y, const double *p, double *dy);
void model_jac(double t, const double *y, const double *p, double *values);
void model_dfdp(double t, const double *y, const double *p, double *values);
void model_dfdt(double t, const double *y, const double *p, double *dt);

/* For adjoints: (df/dy)' v, one number for each state, and (df/dp)' v, one for each parameter. */
void model_jtv(double t, const double *y, const double *p, const double *v, double *out);
void model_ptv(double t, const double *y, const double *p, const double *v, double *out);
#endif
