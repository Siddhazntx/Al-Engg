#include <iostream>
#include <vector>
#include <string>
using namespace std;

// Add two integers and return their sum
int add(int a, int b) {
    return a + b;
}

// Multiply two integers and return their product
int multiply(int a, int b) {
    return a * b;
}

int modulus(int a, int b) {
    if (b == 0) {
        // Modulus by zero is undefined; return 0 as a safe default.
        return 0;
    }
    int r = a % b;
    // Ensure the result is always non‑negative, matching the mathematical definition of modulus.
    if (r < 0) {
        // Adjust based on the sign of the divisor.
        r += (b > 0) ? b : -b;
    }
    return r;
}

// Compute the sum of all elements in a vector
int sumArray(const std::vector<int>& numbers) {
    int total = 0;
    for (size_t i = 0; i < numbers.size(); ++i) {
        total += numbers[i];
    }
    return total;
}

int main() {
    int x = 10;
    int y = 5;

    cout << "Sum: " << add(x, y) <<endl;
    cout << "Product: " << multiply(x, y) <<endl;

    vector<int> values = {1, 2, 3, 4, 5};
    cout << "Array Sum: " << sumArray(values) <<endl;
    int a = 10;
    int b = -2;
    cout<<"Modulus:" << modulus(a,b)<<endl;

    return 0;
}
