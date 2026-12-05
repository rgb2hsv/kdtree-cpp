from conan import ConanFile
from conan.tools.build import check_min_cppstd
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout


class LibKdtreeConan(ConanFile):
    name = "kdtree-cpp"
    version = "0.1.0"
    description = "C++20 KD-tree header library"
    license = "MIT"
    url = "https://github.com/rgb2hsv/kdtree-cpp"
    package_type = "header-library"
    settings = "os", "arch", "compiler", "build_type"
    exports_sources = "CMakeLists.txt", "src/*", "tests/*", "LICENSE"
    no_copy_source = True

    def validate(self):
        check_min_cppstd(self, 20)

    def build_requirements(self):
        if not self.conf.get("tools.build:skip_test", default=True, check_type=bool):
            self.test_requires("gtest/1.17.0")

    def layout(self):
        cmake_layout(self)

    def generate(self):
        tc = CMakeToolchain(self)
        tc.cache_variables["LIBKDTREE_USE_CONAN"] = True
        tc.cache_variables["LIBKDTREE_BUILD_TESTS"] = not self.conf.get(
            "tools.build:skip_test", default=True, check_type=bool)
        tc.generate()
        CMakeDeps(self).generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()
        if not self.conf.get("tools.build:skip_test", default=True, check_type=bool):
            cmake.ctest()

    def package(self):
        CMake(self).install()

    def package_id(self):
        self.info.clear()

    def package_info(self):
        self.cpp_info.set_property("cmake_file_name", "libkdtree")
        self.cpp_info.set_property("cmake_target_name", "libkdtree::libkdtree")
        self.cpp_info.bindirs = []
        self.cpp_info.libdirs = []
