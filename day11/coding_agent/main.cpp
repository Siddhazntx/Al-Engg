#include <iostream>
#include <vector>
#include <string>

// Add two integers and return their sum
int add(int a, int b) {
    return a + b;
}

// Multiply two integers and return their product
int multiply(int a, int b) {
    return a * b;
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

    std::cout << "Sum: " << add(x, y) << std::endl;
    std::cout << "Product: " << multiply(x, y) << std::endl;

    std::vector<int> values = {1, 2, 3, 4, 5};
    std::cout << "Array Sum: " << sumArray(values) << std::endl;

    return 0;
}
