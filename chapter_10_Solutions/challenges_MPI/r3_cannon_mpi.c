/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 10. Annotated Solutions
   Section: MPI challenges
   Listing 10.3 (repository: introduction-parallel-computing) */

/* r3_cannon_mpi.c - Challenge 3: Cannon's algorithm on a q x q grid.
   Each process holds one block of A, B and C; the blocks of A rotate
   to the left and those of B upwards in each of the q steps. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, p, n = (argc > 1) ? atoi(argv[1]) : 480;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    int q = (int)(sqrt((double)p) + 0.5);
    if (q * q != p || n % q != 0) {
        if (rank == 0)
            printf("p must be a square and n a multiple of sqrt(p)\n");
        MPI_Finalize();
        return 1;
    }
    int b = n / q, row = rank / q, col = rank % q, nb = b * b;
    double *A = malloc(nb * sizeof(double)), *B = malloc(nb * sizeof(double));
    double *C = calloc(nb, sizeof(double)), *tmp = malloc(nb * sizeof(double));
    /* Blocks: A(i,j) = global i + j, B = identity -> C must equal A */
    for (int i = 0; i < b; i++)
        for (int j = 0; j < b; j++) {
            int gi = row * b + i, gj = col * b + j;
            A[i * b + j] = gi + gj;
            B[i * b + j] = (gi == gj) ? 1.0 : 0.0;
        }
    #define RANK(r, c) ((((r) + q) % q) * q + (((c) + q) % q))
    /* Initial alignment: A is shifted 'row' positions to the left,
       B is shifted 'col' positions upwards */
    MPI_Sendrecv(A, nb, MPI_DOUBLE, RANK(row, col - row), 0, tmp, nb,
                 MPI_DOUBLE, RANK(row, col + row), 0, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
    double *t = A; A = tmp; tmp = t;
    MPI_Sendrecv(B, nb, MPI_DOUBLE, RANK(row - col, col), 1, tmp, nb,
                 MPI_DOUBLE, RANK(row + col, col), 1, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
    t = B; B = tmp; tmp = t;
    for (int step = 0; step < q; step++) {
        for (int i = 0; i < b; i++)                  /* C += A * B (local) */
            for (int k = 0; k < b; k++)
                for (int j = 0; j < b; j++)
                    C[i * b + j] += A[i * b + k] * B[k * b + j];
        MPI_Sendrecv(A, nb, MPI_DOUBLE, RANK(row, col - 1), 2, tmp, nb,
                     MPI_DOUBLE, RANK(row, col + 1), 2, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);          /* A: rotate left */
        t = A; A = tmp; tmp = t;
        MPI_Sendrecv(B, nb, MPI_DOUBLE, RANK(row - 1, col), 3, tmp, nb,
                     MPI_DOUBLE, RANK(row + 1, col), 3, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);          /* B: rotate upwards */
        t = B; B = tmp; tmp = t;
    }
    double err = 0.0, err_max;           /* C must equal the original A */
    for (int i = 0; i < b; i++)
        for (int j = 0; j < b; j++)
            err = fmax(err, fabs(C[i * b + j] - (row * b + i + col * b + j)));
    MPI_Reduce(&err, &err_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("Cannon n=%d, grid %dx%d: max error = %g\n",
               n, q, q, err_max);
    free(A); free(B); free(C); free(tmp);
    MPI_Finalize();
    return 0;
}
