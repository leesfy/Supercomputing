#include <cmath>
#include <cstdio>
#include <vector>
#include <iostream>
#include <string>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <algorithm> 
#include <mpi.h>
#include <numeric>

using row = std::vector<double>;
using matrix = std::vector<row>;

double EPS;

// Вспомогательная структура для распределения данных
struct DistributionInfo {
    std::vector<int> counts;
    std::vector<int> displs;
    int local_rows;
    int start_row;
    int end_row;
};

DistributionInfo get_distribution(int total_rows, int size, int rank) {
    DistributionInfo info;
    info.counts.resize(size);
    info.displs.resize(size);
    
    for (int p = 0; p < size; ++p) {
        info.counts[p] = total_rows / size + (p < (total_rows % size) ? 1 : 0);
    }
    info.displs[0] = 1;  
    for (int p = 1; p < size; ++p) {
        info.displs[p] = info.displs[p-1] + info.counts[p-1];
    }
    
    info.local_rows = info.counts[rank];
    info.start_row = info.displs[rank];
    info.end_row = info.start_row + info.local_rows - 1;
    
    return info;
}

double vertical_intersection_length(const double x_mid, const double y_mid, const double h2) {
    double y = 4 * (1 - std::abs(x_mid) / 3);
    double l_inside = std::min(std::max(y - (y_mid - h2/2), 0.0), h2);
    double integral = l_inside * 1.0 + (h2 - l_inside ) * (1.0 / EPS);
    return integral/h2;
}

double horizontal_intersection_length(const double x_mid, const double y_mid, const double h1) {
    double x = 3 * (1 - y_mid / 4);
    double x_left = std::min(std::max(-x - (x_mid - h1/2), 0.0), h1);
    double x_right = std::min(std::max(x_mid + h1/2 - x, 0.0), h1);
    double l_inside = h1 - x_left - x_right;
    double integral = l_inside * 1.0 + (h1 - l_inside) * (1.0 / EPS);
    return integral/h1;
}

inline double area_of_triangle(double x0, double y0){
    double x = 3*(1 - y0/4);
    double y = 4*(1 - x0/3);
    return double(y0/4 + x0/3 < 1)*0.5*std::abs(x - x0)*std::abs(y - y0);
}

inline double cell_intersection_area_primitive(double xleft, double xright, double ybottom, double ytop){
    return area_of_triangle(xleft, ybottom) + area_of_triangle(xright, ytop) - area_of_triangle(xleft, ytop) - area_of_triangle(xright, ybottom);
}

double cell_intersection_area(double x0, double y0, double hx, double hy) {
    double xright = x0 + hx/2;
    double xleft = x0 - hx/2;
    double ytop = y0 + hy/2;
    double ybottom = y0 - hy/2;
    double sright = cell_intersection_area_primitive(std::max(xleft, 0.0), std::max(xright, 0.0), ybottom, ytop);
    double sleft = cell_intersection_area_primitive(std::max(-xright, 0.0), std::max(-xleft, 0.0), ybottom, ytop);
    return sright + sleft;
}

double calc_integr_F(const double x_mid, const double y_mid, const double h1, const double h2) {
    double area = cell_intersection_area(x_mid, y_mid, h1, h2);
    return area / (h1*h2);
}

double scalar_product_mpi(const matrix &a, const matrix &b, const double h1, const double h2, const int M, const int N, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    DistributionInfo info = get_distribution(M - 1, size, rank);
    
    double local_result = 0.0;
    for (int i = info.start_row; i < info.start_row + info.local_rows; ++i) {
        for (int j = 1; j < N; ++j) {
            local_result += a[i][j] * b[i][j];
        }
    }
    local_result *= h1 * h2;

    double global_result = 0.0;
    MPI_Allreduce(&local_result, &global_result, 1, MPI_DOUBLE, MPI_SUM, comm);
    return global_result;
}

class SparseMatrix {
public:
    matrix above_row;
    matrix below_row;
    matrix right_col;
    matrix left_col;
    matrix main_diag;
    
    SparseMatrix(const int M, const int N) {
        above_row = std::vector<row>(M + 1, row(N + 1));
        below_row = std::vector<row>(M + 1, row(N + 1));
        right_col = std::vector<row>(M + 1, row(N + 1));
        left_col = std::vector<row>(M + 1, row(N + 1));
        main_diag   = std::vector<row>(M + 1, row(N + 1));
    };
};

void construct_system_matrix(SparseMatrix &A, const matrix &A_coef, const matrix &B_coef, const double h1, const double h2, const int M, const int N) {
    auto square_h1 = h1 * h1;
    auto square_h2 = h2 * h2;
    
    for(int i = 1; i < M; ++i) {
        for(int j = 1; j < N; ++j) {
            A.below_row[i][j] = -A_coef[i][j] / square_h1;
            A.above_row[i][j] = -A_coef[i + 1][j] / square_h1;

            A.left_col[i][j] = -B_coef[i][j] / square_h2;
            A.right_col[i][j] = -B_coef[i][j + 1] / square_h2;

            A.main_diag[i][j] = (A_coef[i][j] + A_coef[i + 1][j]) / square_h1 + (B_coef[i][j] + B_coef[i][j + 1]) / square_h2;
        }
    }
};

void calc_zk_mpi(matrix &zk, const SparseMatrix &A, const matrix &rk, const int M, const int N, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    DistributionInfo info = get_distribution(M - 1, size, rank);

    for (int i = info.start_row; i < info.start_row + info.local_rows; ++i) {
        for (int j = 1; j < N; ++j) {
            zk[i][j] = rk[i][j] / (A.main_diag[i][j] + 1e-20);
        }
    }
};

void sparse_matvec_mpi(matrix &res, const SparseMatrix &A, const matrix &w, const int M, const int N, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    DistributionInfo info = get_distribution(M - 1, size, rank);
    
    if (info.local_rows == 0) {
        return;
    }

    int row_stride = N + 1;
    matrix w_local(info.local_rows + 2, row(row_stride, 0.0));

    for (int li = 1; li <= info.local_rows; ++li) {
        int gi = info.start_row + (li - 1);
        for (int j = 0; j < row_stride; ++j) {
            w_local[li][j] = w[gi][j];
        }
    }

    std::vector<double> send_up(row_stride), send_down(row_stride);
    std::vector<double> recv_up(row_stride), recv_down(row_stride);
    MPI_Request reqs[4];
    int rcount = 0;

    int up = (rank > 0 ? rank - 1 : MPI_PROC_NULL);
    int down = (rank < size - 1 ? rank + 1 : MPI_PROC_NULL);

    for (int j = 0; j < row_stride; ++j) {
        send_up[j] = w_local[1][j];
        send_down[j] = w_local[info.local_rows][j];
    }

    if (up != MPI_PROC_NULL) {
        MPI_Irecv(recv_up.data(), row_stride, MPI_DOUBLE, up, 101, comm, &reqs[rcount++]);
    }
    if (down != MPI_PROC_NULL) {
        MPI_Irecv(recv_down.data(), row_stride, MPI_DOUBLE, down, 102, comm, &reqs[rcount++]);
    }
    if (up != MPI_PROC_NULL) {
        MPI_Isend(send_up.data(), row_stride, MPI_DOUBLE, up, 102, comm, &reqs[rcount++]);
    }
    if (down != MPI_PROC_NULL) {
        MPI_Isend(send_down.data(), row_stride, MPI_DOUBLE, down, 101, comm, &reqs[rcount++]);
    }

    if (rcount > 0) {
        MPI_Waitall(rcount, reqs, MPI_STATUSES_IGNORE);
    }

    if (up != MPI_PROC_NULL) {
        for (int j = 0; j < row_stride; ++j) {
            w_local[0][j] = recv_up[j];
        }
    } else {
        for (int j = 0; j < row_stride; ++j) {
            w_local[0][j] = 0.0;
        }
    }
    
    if (down != MPI_PROC_NULL) {
        for (int j = 0; j < row_stride; ++j) {
            w_local[info.local_rows + 1][j] = recv_down[j];
        }
    } else {
        for (int j = 0; j < row_stride; ++j) {
            w_local[info.local_rows + 1][j] = 0.0;
        }
    }

    for (int li = 1; li <= info.local_rows; ++li) {
        int gi = info.start_row + (li - 1);
        for (int j = 1; j < N; ++j) {
            res[gi][j] =
                A.main_diag[gi][j] * w_local[li][j]
                + A.left_col[gi][j] * w_local[li][j - 1]
                + A.right_col[gi][j] * w_local[li][j + 1]  
                + A.below_row[gi][j] * w_local[li - 1][j]
                + A.above_row[gi][j] * w_local[li + 1][j];
        }
    }
}

void update_vectors_mpi(matrix &wk, matrix &rk, const matrix &pk, const matrix &part_energy_norm, 
                       double alpha_kp1, const int M, const int N, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    DistributionInfo info = get_distribution(M - 1, size, rank);

    for (int i = info.start_row; i < info.start_row + info.local_rows; ++i) {
        for (int j = 1; j < N; ++j) {
            wk[i][j] += alpha_kp1 * pk[i][j];
            rk[i][j] -= alpha_kp1 * part_energy_norm[i][j];
        }
    }
}

void init_pk_mpi(matrix &pk, const matrix &zk, const int M, const int N, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    DistributionInfo info = get_distribution(M - 1, size, rank);

    for (int i = info.start_row; i < info.start_row + info.local_rows; ++i) {
        for (int j = 1; j < N; ++j) {
            pk[i][j] = zk[i][j];
        }
    }
}

void update_pk_mpi(matrix &pk, const matrix &zk, double beta_kp1, const int M, const int N, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    DistributionInfo info = get_distribution(M - 1, size, rank);

    for (int i = info.start_row; i < info.start_row + info.local_rows; ++i) {
        for (int j = 1; j < N; ++j) {
            pk[i][j] = zk[i][j] + beta_kp1 * pk[i][j];
        }
    }
}

double find_max_mpi(const matrix &vec, const int M, const int N, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    DistributionInfo info = get_distribution(M - 1, size, rank);
    
    double local_max = -1e300;
    for (int i = info.start_row; i < info.start_row + info.local_rows; ++i) {
        for (int j = 1; j < N; ++j) {
            local_max = std::max(local_max, std::abs(vec[i][j]));
        }
    }

    double global_max;
    MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);
    return global_max;
}

void solve_system(matrix &wk, const SparseMatrix &A, const matrix &F, const int M, const int N, const double precision, const double max_iter, const double h1, const double h2) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    matrix part_energy_norm = std::vector<row>(M + 1, row(N + 1));
    matrix rk = std::vector<row>(M + 1, row(N + 1));
    matrix zk = std::vector<row>(M + 1, row(N + 1));
    matrix pk = std::vector<row>(M + 1, row(N + 1));

    DistributionInfo info = get_distribution(M - 1, size, rank);

    sparse_matvec_mpi(part_energy_norm, A, wk, M, N, MPI_COMM_WORLD);
    
    for (int i = info.start_row; i < info.start_row + info.local_rows; ++i) {
        for (int j = 1; j < N; ++j) {
            rk[i][j] = F[i][j] - part_energy_norm[i][j];
        }
    }
    
    calc_zk_mpi(zk, A, rk, M, N, MPI_COMM_WORLD);
    init_pk_mpi(pk, zk, M, N, MPI_COMM_WORLD);

    auto zr_scalar = scalar_product_mpi(zk, rk, h1, h2, M, N, MPI_COMM_WORLD);
    
    for (int iter = 1; iter <= max_iter; ++iter) {
        sparse_matvec_mpi(part_energy_norm, A, pk, M, N, MPI_COMM_WORLD);
        
        double denominator = scalar_product_mpi(pk, part_energy_norm, h1, h2, M, N, MPI_COMM_WORLD);
        if (std::abs(denominator) < 1e-20) denominator = 1e-20;
        auto alpha_kp1 = zr_scalar / denominator;
        
        update_vectors_mpi(wk, rk, pk, part_energy_norm, alpha_kp1, M, N, MPI_COMM_WORLD);
        
        double max_update = find_max_mpi(pk, M, N, MPI_COMM_WORLD) * std::abs(alpha_kp1);
        double rk_norm = scalar_product_mpi(rk, rk, h1, h2, M, N, MPI_COMM_WORLD);
        
        if (max_update < precision || rk_norm < precision){
            if (rank == 0) {
                printf("END ITER = %d, max_update = %e, (rk, rk) = %e\n", iter, max_update, rk_norm);
            }
            break;
        }

        calc_zk_mpi(zk, A, rk, M, N, MPI_COMM_WORLD);
        auto zr_scalar_tmp = scalar_product_mpi(zk, rk, h1, h2, M, N, MPI_COMM_WORLD);
        
        if (std::abs(zr_scalar) < 1e-20) zr_scalar = 1e-20;
        double beta_kp1 = zr_scalar_tmp / zr_scalar;

        update_pk_mpi(pk, zk, beta_kp1, M, N, MPI_COMM_WORLD);
        zr_scalar = zr_scalar_tmp;
    }
    
    for (int i = 1; i < M; ++i) {
        MPI_Bcast(wk[i].data(), N + 1, MPI_DOUBLE, (i - 1) / info.counts[0], MPI_COMM_WORLD);
    }
}

void initialize_system(SparseMatrix &A, matrix &F, const int M, const int N, double &h1, double &h2) {
    const double x_min = -3.0, x_max = 3.0;
    const double y_min =  0.0, y_max = 4.0;

    h1 = (x_max - x_min) / M;
    h2 = (y_max - y_min) / N;

    EPS = std::max(h1, h2);
    EPS *= EPS;

    matrix A_coef = std::vector<row>(M + 1, row(N + 1));
    matrix B_coef = std::vector<row>(M + 1, row(N + 1));

    for (int i = 1; i <= M; ++i) {
        for (int j = 1; j <= N; ++j) {
            const double x = x_min + h1/2 * (2*i - 1);
            const double y = y_min + h2/2 * (2*j - 1);

            A_coef[i][j] = vertical_intersection_length(x, y, h2);
            B_coef[i][j] = horizontal_intersection_length(x, y, h1);
            F[i][j] = calc_integr_F(x, y, h1, h2);
        }
    }
    construct_system_matrix(A, A_coef, B_coef, h1, h2, M, N);
}


int main(int argC, char* argv[]) {
    MPI_Init(&argC, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argC < 4) {
        if (rank == 0) {
            std::cout << "Usage: " << argv[0] << " M N out_file\n";
        }
        MPI_Finalize();
        return 1;
    }
    int M = std::stoi(argv[1]);
    int N = std::stoi(argv[2]);
    std::string name = std::string(argv[3]);
    
    if (rank == 0) {
        printf("M = %d, N = %d, Processes = %d\n", M, N, size);
    }

    auto start_time_c = std::chrono::steady_clock::now(); 

    double h1, h2;
    double precision = 1e-11;
    int max_iter = 5000;

    matrix F = std::vector<row>(M + 1, row(N + 1));
    SparseMatrix A(M, N);

    initialize_system(A, F, M, N, h1, h2);

    matrix wk = std::vector<row>(M + 1, row(N + 1));  
    solve_system(wk, A, F, M, N, precision, max_iter, h1, h2);

    auto end_time_c = std::chrono::steady_clock::now(); 
    std::chrono::duration<double> elapsed = end_time_c - start_time_c;
    
    if (rank == 0) {
        std::cout << "Total c++ time: " << elapsed.count() << " seconds." << std::endl;
        // std::cout << "max w = " << max_wk << std::endl;
        // std::cout << "mean w = " << s / (M * N) << std::endl;

        std::ofstream fout(name);
        for (int j = 1; j < N; ++j) {
            for (int i = 1; i < M; ++i) {
                fout << wk[i][j] << (i==M-1 ? '\n' : ',');
            }
        }
        fout.close();
    }

    MPI_Finalize();
    return 0;
}