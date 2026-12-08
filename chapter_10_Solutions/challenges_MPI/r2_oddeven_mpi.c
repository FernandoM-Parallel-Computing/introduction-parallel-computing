/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 10. Annotated Solutions
   Section: MPI challenges
   Listing 10.2 (repository: introduction-parallel-computing) */

/* r2_oddeven_mpi.c - Challenge 2: odd-even transposition sort.
   Each process sorts its block and, in p phases, exchanges with a neighbour
   and keeps the lower or upper half of the merge. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#define NLOC 100000

static int cmp(const void *a, const void *b)
{ int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }

/* Merges the (sorted) blocks a and b and leaves the requested half in a */
static void merge(int *a, const int *b, int n, int lower, int *tmp)
{
    if (lower) {
        for (int i = 0, j = 0, k = 0; k < n; k++)
            tmp[k] = (j >= n || (i < n && a[i] <= b[j])) ? a[i++] : b[j++];
    } else {
        for (int i = n - 1, j = n - 1, k = n - 1; k >= 0; k--)
            tmp[k] = (j < 0 || (i >= 0 && a[i] >= b[j])) ? a[i--] : b[j--];
    }
    memcpy(a, tmp, n * sizeof(int));
}

int main(int argc, char *argv[])
{
    int rank, p;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    int *a = malloc(NLOC * sizeof(int)), *b = malloc(NLOC * sizeof(int));
    int *tmp = malloc(NLOC * sizeof(int));
    srand(17 + rank);
    for (int i = 0; i < NLOC; i++) a[i] = rand() % 1000000;
    qsort(a, NLOC, sizeof(int), cmp);                   /* local sort */

    for (int phase = 0; phase < p; phase++) {
        /* even phase: pairs (0,1),(2,3)...; odd phase: (1,2),(3,4)... */
        int partner = (phase % 2 == rank % 2) ? rank + 1 : rank - 1;
        if (partner < 0 || partner >= p) continue;      /* no partner */
        MPI_Sendrecv(a, NLOC, MPI_INT, partner, 0, b, NLOC, MPI_INT, partner, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        merge(a, b, NLOC, rank < partner, tmp);
    }
    /* Check: sorted block and boundary with the right-hand neighbour */
    int ok = 1, first_right;
    for (int i = 1; i < NLOC; i++) if (a[i - 1] > a[i]) ok = 0;
    int left = rank > 0 ? rank - 1 : MPI_PROC_NULL;
    int right = rank < p - 1 ? rank + 1 : MPI_PROC_NULL;
    MPI_Sendrecv(&a[0], 1, MPI_INT, left, 1, &first_right, 1, MPI_INT, right, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (rank < p - 1 && a[NLOC - 1] > first_right) ok = 0;
    int all_ok;
    MPI_Reduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("%d processes x %d values: %s\n", p, NLOC,
                          all_ok ? "globally sorted" : "ERROR");
    free(a); free(b); free(tmp);
    MPI_Finalize();
    return 0;
}
