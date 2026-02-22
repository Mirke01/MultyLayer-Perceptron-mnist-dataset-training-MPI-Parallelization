#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <algorithm>
#include <fstream>

using namespace std;
using namespace std::chrono;

//////////////////////////////////////////////////////////////
// ACTIVATION FUNCTIONS
//////////////////////////////////////////////////////////////

double relu(double x) { return x > 0 ? x : 0; }
double relu_derivative(double x) { return x > 0 ? 1 : 0; }

vector<double> softmax(const vector<double>& z) {
    vector<double> result(z.size());
    double max_val = *max_element(z.begin(), z.end());
    double sum = 0.0;

    for (size_t i = 0; i < z.size(); i++) {
        result[i] = exp(z[i] - max_val);
        sum += result[i];
    }

    for (size_t i = 0; i < z.size(); i++)
        result[i] /= sum;

    return result;
}

//////////////////////////////////////////////////////////////
// MLP CLASS
//////////////////////////////////////////////////////////////

class MLP {
private:
    vector<int> layers;
    vector<vector<vector<double>>> W;
    vector<vector<double>> b;
    double lr;

public:

    //////////////////////////////////////////////////////////
    // Construcotr
    //////////////////////////////////////////////////////////

    MLP(const vector<int>& layers_, double learning_rate)
        : layers(layers_), lr(learning_rate) {

        random_device rd;
        mt19937 gen(rd());
        normal_distribution<> dist(0, 1);

        for (size_t l = 1; l < layers.size(); l++) {
            W.push_back(vector<vector<double>>(layers[l],
                vector<double>(layers[l - 1])));
            b.push_back(vector<double>(layers[l], 0.0));

            for (int i = 0; i < layers[l]; i++)
                for (int j = 0; j < layers[l - 1]; j++)
                    W[l - 1][i][j] = dist(gen) * 0.01;
        }
    }

    //////////////////////////////////////////////////////////
    // FORWARD PASS
    //////////////////////////////////////////////////////////

    vector<double> forward(const vector<double>& input,
                           vector<vector<double>>& activations,
                           vector<vector<double>>& zs) {

        activations.clear();
        zs.clear();
        activations.push_back(input);

        for (size_t l = 0; l < W.size(); l++) {

            vector<double> z(layers[l + 1], 0.0);

            for (int i = 0; i < layers[l + 1]; i++) {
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

    //////////////////////////////////////////////////////////
    // MINI-BATCH TRAINING
    //////////////////////////////////////////////////////////

    void train_epoch(const vector<vector<double>>& X,
                     const vector<vector<double>>& Y,
                     int batch_size) {

        int n = X.size();

        for (int batch_start = 0; batch_start < n; batch_start += batch_size) {

            int batch_end = min(batch_start + batch_size, n);

            // Gradients accumulated per batch
            vector<vector<vector<double>>> dW = W;
            vector<vector<double>> db = b;

            for (size_t l = 0; l < W.size(); l++) {
                for (size_t i = 0; i < W[l].size(); i++) {
                    fill(dW[l][i].begin(), dW[l][i].end(), 0.0);
                }
                fill(db[l].begin(), db[l].end(), 0.0);
            }

            // Go through batch
            for (int sample = batch_start; sample < batch_end; sample++) {

                vector<vector<double>> activations;
                vector<vector<double>> zs;

                vector<double> output =
                    forward(X[sample], activations, zs);

                vector<double> delta = output;

                for (size_t i = 0; i < delta.size(); i++)
                    delta[i] -= Y[sample][i];

                for (int l = W.size() - 1; l >= 0; l--) {

                    for (int i = 0; i < layers[l + 1]; i++) {
                        db[l][i] += delta[i];
                        for (int j = 0; j < layers[l]; j++)
                            dW[l][i][j] += delta[i] * activations[l][j];
                    }

                    if (l > 0) {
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

            // Update weights after batch
            int current_batch_size = batch_end - batch_start;

            for (size_t l = 0; l < W.size(); l++)
                for (size_t i = 0; i < W[l].size(); i++)
                    for (size_t j = 0; j < W[l][i].size(); j++)
                        W[l][i][j] -=
                            lr * dW[l][i][j] / current_batch_size;
        }
    }

    //////////////////////////////////////////////////////////
    // ACCURACY FUNCTION
    //////////////////////////////////////////////////////////

    double accuracy(const vector<vector<double>>& X,
                    const vector<vector<double>>& Y) {

        int correct = 0;

        for (size_t i = 0; i < X.size(); i++) {

            vector<vector<double>> a, z;
            vector<double> output = forward(X[i], a, z);

            int predicted =
                max_element(output.begin(), output.end()) - output.begin();

            int actual =
                max_element(Y[i].begin(), Y[i].end()) - Y[i].begin();

            if (predicted == actual)
                correct++;
        }

        return (double)correct / X.size();
    }
};

//////////////////////////////////////////////////////////
// REVERS_INT FUNCTION
//////////////////////////////////////////////////////////

int reverse_int(int i) {
    unsigned char c1 = i & 255;
    unsigned char c2 = (i >> 8) & 255;
    unsigned char c3 = (i >> 16) & 255;
    unsigned char c4 = (i >> 24) & 255;

    return ((int)c1 << 24) |
           ((int)c2 << 16) |
           ((int)c3 << 8) |
           c4;
}

//////////////////////////////////////////////////////////
// LOAD_MMIST_IMAGES FUNCTION
//////////////////////////////////////////////////////////

vector<vector<double>> load_mnist_images(const string& filename) {

    ifstream file(filename, ios::binary);

    if (!file.is_open()) {
        cerr << "Cannot open file: " << filename << endl;
        exit(1);
    }

    int magic_number = 0;
    int number_of_images = 0;
    int rows = 0;
    int cols = 0;

    file.read((char*)&magic_number, sizeof(magic_number));
    magic_number = reverse_int(magic_number);

    file.read((char*)&number_of_images, sizeof(number_of_images));
    number_of_images = reverse_int(number_of_images);

    file.read((char*)&rows, sizeof(rows));
    rows = reverse_int(rows);

    file.read((char*)&cols, sizeof(cols));
    cols = reverse_int(cols);

    vector<vector<double>> images(number_of_images,
                                  vector<double>(rows * cols));

    for (int i = 0; i < number_of_images; i++) {
        for (int j = 0; j < rows * cols; j++) {
            unsigned char pixel = 0;
            file.read((char*)&pixel, sizeof(pixel));
            images[i][j] = pixel / 255.0;
        }
    }

    return images;
}


//////////////////////////////////////////////////////////
// LOAD_MMIST_LABES FUNCTION
//////////////////////////////////////////////////////////
vector<vector<double>> load_mnist_labels(const string& filename) {

    ifstream file(filename, ios::binary);

    if (!file.is_open()) {
        cerr << "Cannot open file: " << filename << endl;
        exit(1);
    }

    int magic_number = 0;
    int number_of_labels = 0;

    file.read((char*)&magic_number, sizeof(magic_number));
    magic_number = reverse_int(magic_number);

    file.read((char*)&number_of_labels, sizeof(number_of_labels));
    number_of_labels = reverse_int(number_of_labels);

    vector<vector<double>> labels(number_of_labels,
                                  vector<double>(10, 0.0));

    for (int i = 0; i < number_of_labels; i++) {
        unsigned char label = 0;
        file.read((char*)&label, sizeof(label));
        labels[i][label] = 1.0;
    }

    return labels;
}



//////////////////////////////////////////////////////////
// MAIN FUNCTION
//////////////////////////////////////////////////////////

int main() {

    cout << "Loading MNIST...\n";

    auto X_train = load_mnist_images("train-images-idx3-ubyte");
    auto Y_train = load_mnist_labels("train-labels-idx1-ubyte");

    auto X_test = load_mnist_images("t10k-images-idx3-ubyte");
    auto Y_test = load_mnist_labels("t10k-labels-idx1-ubyte");

    int epochs = 3;
    int batch_size = 32;
    double lr = 0.01;

    // Network Architectures -> SMALL, MEDIUM & LARGE
    vector<pair<string, vector<int>>> architectures = {
        {"SMALL",  {784, 64, 10}},
        {"MEDIUM", {784, 128, 64, 10}},
        {"LARGE",  {784, 256, 128, 64, 10}}
    };

    cout << "\n==============================" << endl;
    cout << " SEQUENTIAL MLP BENCHMARK " << endl;
    cout << "==============================\n" << endl;

    for (auto& arch : architectures) {

        string name = arch.first;
        vector<int> layers = arch.second;

        cout << "Architecture: " << name << endl;
        cout << "Layers: ";
        for (int l : layers) cout << l << " ";
        cout << "\n" << endl;

        MLP net(layers, lr);

        double total_time = 0.0;

        for (int e = 0; e < epochs; e++) {

            auto start = chrono::high_resolution_clock::now();

            net.train_epoch(X_train, Y_train, batch_size);

            auto end = chrono::high_resolution_clock::now();

            double epoch_time =
                chrono::duration_cast<chrono::milliseconds>(end - start).count();

            total_time += epoch_time;

            double acc = net.accuracy(X_test, Y_test);

            cout << "Epoch " << e + 1
                 << " | Time: " << epoch_time << " ms"
                 << " | Accuracy: " << acc * 100 << " %" << endl;
        }

        //////////////////////////////////////////////////////

        cout << "\nAverage epoch time: "
             << total_time / epochs << " ms" << endl;

        cout << "\n-----------------------------------\n" << endl;
    }

    return 0;
}
