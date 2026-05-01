#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <algorithm>
#include <fstream>
#include <mpi.h>

using namespace std;
using namespace std::chrono;

//////////////////////////////////////////////////////////////
// AKTIVACIONE FUNKCIJE
//////////////////////////////////////////////////////////////

double relu(double x) { return x > 0 ? x : 0; }
double relu_derivative(double x) { return x > 0 ? 1 : 0; }

vector<double> softmax(const vector<double> &z)
{
    vector<double> result(z.size());
    double max_val = *max_element(z.begin(), z.end());
    double sum = 0.0;
    for (size_t i = 0; i < z.size(); i++)
    {
        result[i] = exp(z[i] - max_val);
        sum += result[i];
    }
    for (size_t i = 0; i < z.size(); i++)
        result[i] /= sum;
    return result;
}

//////////////////////////////////////////////////////////////
// MLP KLASA
//////////////////////////////////////////////////////////////

class MLP
{
public:
    vector<int> layers;
    vector<vector<vector<double>>> W;
    vector<vector<double>> b;
    double lr;

    //////////////////////////////////////////////////////////////
    // Konstruktor
    //////////////////////////////////////////////////////////////
    MLP(const vector<int> &layers_, double learning_rate)
        : layers(layers_), lr(learning_rate)
    {

        // FIKSNI SEED: Svi procesi moraju imati iste početne težine
        mt19937 gen(42);
        normal_distribution<> dist(0, 1);

        for (size_t l = 1; l < layers.size(); l++)
        {
            W.push_back(vector<vector<double>>(layers[l], vector<double>(layers[l - 1])));
            b.push_back(vector<double>(layers[l], 0.0));
            for (int i = 0; i < layers[l]; i++)
                for (int j = 0; j < layers[l - 1]; j++)
                    W[l - 1][i][j] = dist(gen) * 0.01;
        }
    }

    //////////////////////////////////////////////////////////////
    // Forward pass
    //////////////////////////////////////////////////////////////
    vector<double> forward(const vector<double> &input,
                           vector<vector<double>> &activations,
                           vector<vector<double>> &zs)
    {
        activations.clear();
        zs.clear();
        activations.push_back(input);

        for (size_t l = 0; l < W.size(); l++)
        {
            vector<double> z(layers[l + 1], 0.0);
            for (int i = 0; i < layers[l + 1]; i++)
            {
                z[i] = b[l][i];
                for (int j = 0; j < layers[l]; j++)
                    z[i] += W[l][i][j] * activations[l][j];
            }
            zs.push_back(z);
            vector<double> a(layers[l + 1]);
            if (l == W.size() - 1)
                a = softmax(z);
            else
                for (int i = 0; i < layers[l + 1]; i++)
                    a[i] = relu(z[i]);
            activations.push_back(a);
        }
        return activations.back();
    }

    //////////////////////////////////////////////////////////////
    // Trening
    //////////////////////////////////////////////////////////////
    void train_epoch(const vector<vector<double>> &X_local,
                     const vector<vector<double>> &Y_local,
                     int global_batch_size, int world_size)
    {

        int n_local = X_local.size();
        // Svaki proces obrađuje manji deo batch-a
        int local_batch_size = global_batch_size / world_size;

        for (int batch_start = 0; batch_start < n_local; batch_start += local_batch_size)
        {
            // Primer: batch_start je 0, local_batch_size je 8(4 procesora), n_local je 60000/4=15000, onda je batch_end 8,
            // to znaci da taj procesor obradjuje samo 8 slika tokom mini_batcha-a
            int batch_end = min(batch_start + local_batch_size, n_local);

            // Inicijalizacija gradijenata na nulu
            vector<vector<vector<double>>> dW = W;
            vector<vector<double>> db = b;
            for (size_t l = 0; l < W.size(); l++)
            {
                for (size_t i = 0; i < W[l].size(); i++)
                    fill(dW[l][i].begin(), dW[l][i].end(), 0.0);
                fill(db[l].begin(), db[l].end(), 0.0);
            }

            // Lokalni Backprop
            // Racunanje greske. Greska se racuna kao PREDVIDJENO - TACNO, a zatim se "aktivacija" za taj neuron povecava
            // Primer: Mreza je rekla da je 80% sigurna da je slika 3, a labela kaze da je cifra 3 100%, onda treba povecati tezine
            // koje doprinose cifri 3.
            for (int sample = batch_start; sample < batch_end; sample++)
            {
                vector<vector<double>> activations, zs;
                vector<double> output = forward(X_local[sample], activations, zs);
                vector<double> delta = output;
                for (size_t i = 0; i < delta.size(); i++)
                    delta[i] -= Y_local[sample][i];

                for (int l = W.size() - 1; l >= 0; l--)
                {
                    // Petlja koja ide "unazad" kroz slojeve i racuna gradijente
                    for (int i = 0; i < layers[l + 1]; i++)
                    {
                        db[l][i] += delta[i];
                        for (int j = 0; j < layers[l]; j++)
                            dW[l][i][j] += delta[i] * activations[l][j];
                    }
                    if (l > 0) // ako nije ulazni sloj, racunaj delta za prethodni sloj
                    {
                        vector<double> new_delta(layers[l], 0.0);
                        for (int i = 0; i < layers[l]; i++)
                            for (int j = 0; j < layers[l + 1]; j++)
                                new_delta[i] += W[l][j][i] * delta[j];
                        for (int i = 0; i < layers[l]; i++)
                            new_delta[i] *= relu_derivative(zs[l - 1][i]);
                        delta = new_delta;
                    }
                }
            }

            // SINHRONIZACIJA: Saberi gradijente svih procesa
            for (size_t l = 0; l < W.size(); l++)
            {
                for (size_t i = 0; i < W[l].size(); i++)
                {
                    MPI_Allreduce(MPI_IN_PLACE, dW[l][i].data(), dW[l][i].size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                }
                MPI_Allreduce(MPI_IN_PLACE, db[l].data(), db[l].size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            }

            // Update težina
            for (size_t l = 0; l < W.size(); l++)
            {
                for (size_t i = 0; i < W[l].size(); i++)
                    for (size_t j = 0; j < W[l][i].size(); j++)
                        W[l][i][j] -= lr * dW[l][i][j] / global_batch_size;
                for (size_t i = 0; i < b[l].size(); i++)
                    b[l][i] -= lr * db[l][i] / global_batch_size;
            }
        }
    }

    //////////////////////////////////////////////////////////////
    // Accuracy
    //////////////////////////////////////////////////////////////
    double accuracy(const vector<vector<double>> &X, const vector<vector<double>> &Y)
    {
        int correct = 0;
        for (size_t i = 0; i < X.size(); i++)
        {
            vector<vector<double>> a, z;
            vector<double> output = forward(X[i], a, z);
            int predicted = max_element(output.begin(), output.end()) - output.begin();
            int actual = max_element(Y[i].begin(), Y[i].end()) - Y[i].begin();
            if (predicted == actual)
                correct++;
        }
        return (double)correct / X.size();
    }
};

//////////////////////////////////////////////////////////////
// POMOĆNE FUNKCIJE ZA MNIST
//////////////////////////////////////////////////////////////
int reverse_int(int i)
{
    unsigned char c1 = i & 255, c2 = (i >> 8) & 255, c3 = (i >> 16) & 255, c4 = (i >> 24) & 255;
    return ((int)c1 << 24) | ((int)c2 << 16) | ((int)c3 << 8) | c4;
}

vector<vector<double>> load_mnist_images(const string &filename)
{
    ifstream file(filename, ios::binary);
    if (!file)
        return {};
    int magic, n, rows, cols;
    file.read((char *)&magic, 4);
    file.read((char *)&n, 4);
    file.read((char *)&rows, 4);
    file.read((char *)&cols, 4);
    n = reverse_int(n);
    rows = reverse_int(rows);
    cols = reverse_int(cols);
    vector<vector<double>> images(n, vector<double>(rows * cols));
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < rows * cols; j++)
        {
            unsigned char pixel;
            file.read((char *)&pixel, 1);
            images[i][j] = pixel / 255.0;
        }
    }
    return images;
}

vector<vector<double>> load_mnist_labels(const string &filename)
{
    ifstream file(filename, ios::binary);
    if (!file)
        return {};
    int magic, n;
    file.read((char *)&magic, 4);
    file.read((char *)&n, 4);
    n = reverse_int(n);
    vector<vector<double>> labels(n, vector<double>(10, 0.0));
    for (int i = 0; i < n; i++)
    {
        unsigned char label;
        file.read((char *)&label, 1);
        labels[i][label] = 1.0;
    }
    return labels;
}

//////////////////////////////////////////////////////////////
// MAIN
//////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    auto X_all = load_mnist_images("train-images-idx3-ubyte");
    auto Y_all = load_mnist_labels("train-labels-idx1-ubyte");
    auto X_test = load_mnist_images("t10k-images-idx3-ubyte");
    auto Y_test = load_mnist_labels("t10k-labels-idx1-ubyte");

    // Razdeljivanje podataka
    int total_train = X_all.size();
    int local_n = total_train / size;                             // 60000 slika se deli sa brojem procesora, tako da svaki proces dobije po 60000/size slika
    int start = rank * local_n;                                   // startni broj slike od koje svaki proces počinje da obrađuje, npr. ako je rank 0, onda start = 0, ako je rank 1, onda start = local_n, itd.
    int end = (rank == size - 1) ? total_train : start + local_n; // Redni broj slike na kojoj svaki proces završava sa obradom, npr. ako je rank 0, onda end = local_n, ako je rank 1, onda end = 2*local_n, itd.

    vector<vector<double>> X_local(X_all.begin() + start, X_all.begin() + end); // Svaki proceor sadrzi deo trening skupa, npr.
                                                                                // ako je rank 0, onda X_local sadrzi slike od 0 do local_n-1, ako je rank 1, onda X_local sadrzi slike od local_n do 2*local_n-1, itd.
    vector<vector<double>> Y_local(Y_all.begin() + start, Y_all.begin() + end);

    vector<pair<string, vector<int>>> architectures = {
        {"SMALL", {784, 64, 10}},
        {"MEDIUM", {784, 128, 64, 10}},
        {"LARGE", {784, 256, 128, 64, 10}}};

    if (rank == 0)
        cout << "MPI Training starting with " << size << " processes...\n";

    for (auto &arch : architectures)
    {
        if (rank == 0) // Samo glavni proces ispisuje
            cout << "\nArchitecture: " << arch.first << endl;

        MLP net(arch.second, 0.01);
        for (int e = 0; e < 3; e++)
        {
            MPI_Barrier(MPI_COMM_WORLD);
            auto t1 = high_resolution_clock::now();

            net.train_epoch(X_local, Y_local, 32, size);

            MPI_Barrier(MPI_COMM_WORLD);
            auto t2 = high_resolution_clock::now();

            if (rank == 0)
            {
                double acc = net.accuracy(X_test, Y_test);
                cout << "Epoch " << e + 1 << " | Time: "
                     << duration_cast<milliseconds>(t2 - t1).count()
                     << " ms | Accuracy: " << acc * 100 << "%" << endl;
            }
        }
    }

    MPI_Finalize();
    return 0;
}