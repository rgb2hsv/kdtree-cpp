// Consumer smoke test: the packaged headers are reachable under the spelling real consumers use.
#include <array>
#include <cstdio>
#include <boxtree.hpp>
#include <kdtree.hpp>

int main()
{
    using Point = std::array<float, 3>;
    libkdtree::KDTree<3, Point> tree;
    tree.insert(Point{0.f, 0.f, 0.f});
    tree.insert(Point{1.f, 1.f, 1.f});
    auto [it, dist] = tree.findNearest(Point{0.9f, 0.9f, 0.9f});
    if (it == tree.end() || (*it)[0] != 1.f) {
        std::puts("nearest neighbour lookup failed");
        return 1;
    }
    std::puts("libkdtree test_package OK");
    return 0;
}
