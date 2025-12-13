#include <cmath>
#include <cstdio>
#include <vector>
#include <iostream>
#include <string>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <algorithm>

using row = std::vector<double>;
using matrix = std::vector<row>;

double EPS;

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

double scalar_product(const matrix &a, const matrix &b, const double h1, const double h2, const int M, const int N) {
    double result = 0.;
    #pragma omp parallel for reduction(+:result)
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            result += a[i][j] * b[i][j];
        }
    }
    return result * h1 * h2;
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
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            A.below_row[i][j] = -A_coef[i][j] / square_h1;
            A.above_row[i][j] = -A_coef[i + 1][j] / square_h1;

            A.left_col[i][j] = -B_coef[i][j] / square_h2;
            A.right_col[i][j] = -B_coef[i][j + 1] / square_h2;

            A.main_diag[i][j] = (A_coef[i][j] + A_coef[i + 1][j]) / square_h1 + (B_coef[i][j] + B_coef[i][j + 1]) / square_h2;
        }
    }
};

void calc_zk(matrix &zk, const SparseMatrix &A, const matrix &rk, const int M, const int N) {
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            zk[i][j] = rk[i][j] / (A.main_diag[i][j] + 1e-20);
        }
    }
};

void sparse_matvec(matrix &res, const SparseMatrix &A, const matrix &w, const int M, const int N) {
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            res[i][j] = A.main_diag[i][j] * w[i][j] + A.left_col[i][j] * w[i][j - 1] + A.right_col[i][j] * w[i][j + 1]  
            + A.below_row[i][j] * w[i - 1][j] + A.above_row[i][j] * w[i + 1][j];
        }
    }
};

void solve_system(matrix &wk, const SparseMatrix &A, const matrix &F, const int M, const int N, const double precision, const double max_iter, const double h1, const double h2) {
    matrix part_energy_norm = std::vector<row>(M + 1, row(N + 1));
    matrix rk = std::vector<row>(M + 1, row(N + 1));
    matrix zk = std::vector<row>(M + 1, row(N + 1));
    matrix pk = std::vector<row>(M + 1, row(N + 1));

    sparse_matvec(part_energy_norm, A, wk, M, N);
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            rk[i][j] = F[i][j] - part_energy_norm[i][j];
        }
    }

    calc_zk(zk, A, rk, M, N);
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            pk[i][j] = zk[i][j];
        }
    }

    auto zr_scalar = scalar_product(zk, rk, h1, h2, M, N);
    for (int iter = 1; iter <= max_iter; ++iter) {
        sparse_matvec(part_energy_norm, A, pk, M, N);
        auto alpha_kp1 = zr_scalar / scalar_product(pk, part_energy_norm, h1, h2, M, N);
        double max_val = pk[1][1];

        #pragma omp parallel for collapse(2) reduction(max:max_val)
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j < N; ++j) {
                wk[i][j] += alpha_kp1 * pk[i][j];
                rk[i][j] -= alpha_kp1 * part_energy_norm[i][j];
                max_val = std::max(max_val, alpha_kp1 * pk[i][j]);
            }
        }

        // if (iter % 10 == 1) {
        //     printf("Iter = %d, (rk, rk) = %f\n", iter, scalar_product(rk, rk, h1, h2, M, N));
        // }
        if (max_val < precision){
            printf("END ITER = %d, max_val = %f, (rk, rk) = %f\n", iter, max_val, scalar_product(rk, rk, h1, h2, M, N));
            break;
        }

        calc_zk(zk, A, rk, M, N);
        auto zr_scalar_tmp = scalar_product(zk, rk, h1, h2, M, N);
        double beta_kp1 = zr_scalar_tmp / zr_scalar;

        #pragma omp parallel for collapse(2)
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j <= N; ++j) {
                pk[i][j] = zk[i][j] + beta_kp1 * pk[i][j];
            }
        }
        zr_scalar = zr_scalar_tmp;
    }
};

void initialize_system(SparseMatrix &A, matrix &F, const int M, const int N, double &h1, double &h2) {
    const double x_min = -3.0, x_max = 3.0;
    const double y_min =  0.0, y_max = 4.0;

    h1 = (x_max - x_min) / M;
    h2 = (y_max - y_min) / N;

    EPS = std::max(h1, h2);
    EPS *= EPS;

    matrix A_coef = std::vector<row>(M + 1, row(N + 1));
    matrix B_coef = std::vector<row>(M + 1, row(N + 1));

    #pragma omp parallel for collapse(2)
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
    if (argC < 4) {
        std::cout << "Usage: " << argv[0] << " M N out_file\n";
        return 1;
    }
    int M = std::stoi(argv[1]);
    int N = std::stoi(argv[2]);
    std::string name = std::string(argv[3]);
    printf("M = %d, N = %d\n", M, N);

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
    std::cout << "Total c++ time: " << elapsed.count() << " seconds." << std::endl;

    double max_wk = wk[1][1];
    double s = 0.;
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            max_wk = std::max(max_wk, wk[i][j]);
            s += wk[i][j];
        }
    }
    std::cout << "max w = " << max_wk << std::endl;
    std::cout << "mean w = " << s / (M * N) << std::endl;

    std::ofstream fout(name);
    for (int j = 1; j < N; ++j) {
        for (int i = 1; i < M; ++i) {
            fout << wk[i][j] << (i==M-1 ? '\n' : ',');
        }
    }
    fout.close();

    // std::ofstream fout("solution.csv");
    // for (int j = 1; j < N; ++j) {
    //     for (int i = 1; i < M; ++i) {
    //         fout << wk[i][j] << (i==M-1 ? '\n' : ',');
    //     }
    // }
    // fout.close();
    
    return 0;
}
