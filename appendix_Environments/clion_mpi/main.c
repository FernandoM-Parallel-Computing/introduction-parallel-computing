#include <mpi.h>
#include <stdio.h>

int main(int argc, char** argv) {
    // Initialise the MPI environment
    MPI_Init(&argc, &argv);

    // Get the total number of processes
    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // Get the rank (ID) of the current process
    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    // Get the name of the processor/host
    char processor_name[MPI_MAX_PROCESSOR_NAME];
    int name_len;
    MPI_Get_processor_name(processor_name, &name_len);

    // Print a message from each process
    printf("Hello world from the processor %s, process %d of %d\n",
           processor_name, world_rank, world_size);

    // Shut down the MPI environment
    MPI_Finalize();
    return 0;
}
