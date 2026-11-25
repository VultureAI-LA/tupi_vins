cmake_minimum_required(VERSION 3.5)
project(ov_msckf)

include(${CMAKE_CURRENT_SOURCE_DIR}/../ov_core/cmake/EigenAbi.cmake)

# Include libraries (if we don't have opencv 4, then fallback to opencv 3)
# The OpenCV version needs to match the one used by cv_bridge otherwise you will get a segmentation fault!
find_package(Eigen3 REQUIRED)
# Eigen 5 exports only the Eigen3::Eigen target, not EIGEN3_INCLUDE_DIR
if (NOT EIGEN3_INCLUDE_DIR AND TARGET Eigen3::Eigen)
    get_target_property(EIGEN3_INCLUDE_DIR Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
endif ()
# Skip find_package if OpenCV was already configured (e.g., for cross-compilation)
if (NOT OpenCV_FOUND)
    find_package(OpenCV 3 QUIET)
    if (NOT OpenCV_FOUND)
        find_package(OpenCV 4 QUIET)
        if (NOT OpenCV_FOUND)
            find_package(OpenCV 5 REQUIRED)
        endif ()
    endif ()
endif ()
# Boost is OPTIONAL: the estimator core is boost-free (ChronoProf/FsLite/chi2 table/
# SpscRing in ov_core/src/utils). Only the ROS visualizer builds still touch it;
# ${Boost_LIBRARIES}/${Boost_INCLUDE_DIRS} expand empty when absent.
find_package(Boost QUIET COMPONENTS system filesystem thread date_time)
# ov_msckf has ZERO ceres:: usage -- Ceres intentionally not required or linked (ceres-free init).
message(STATUS "OPENCV: " ${OpenCV_VERSION})

# If we will compile with aruco support
option(ENABLE_ARUCO_TAGS "Enable or disable aruco tag (disable if no contrib modules)" ON)
# OpenCV 5 has no contrib aruco module (ArUco moved into objdetect with a new API)
if (ENABLE_ARUCO_TAGS AND NOT "opencv_aruco" IN_LIST OpenCV_LIBS)
    message(STATUS "OpenCV ${OpenCV_VERSION} has no aruco module, disabling aruco tags")
    set(ENABLE_ARUCO_TAGS OFF)
endif ()
if (NOT ENABLE_ARUCO_TAGS)
    add_definitions(-DENABLE_ARUCO_TAGS=0)
    message(WARNING "DISABLING ARUCOTAG TRACKING!")
else ()
    add_definitions(-DENABLE_ARUCO_TAGS=1)
endif ()

# C++17 required for structured bindings and other modern features
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

# Default build as release
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build, options are: Debug Release RelWithDebInfo MinSizeRel." FORCE)
endif()

# Enable compile optimizations
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64" OR CMAKE_CROSSCOMPILING)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv8.2-a -O3 -ffast-math -fno-finite-math-only -fomit-frame-pointer -fno-signed-zeros -fno-math-errno -funroll-loops -ftree-vectorize")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native -O3 -ffast-math -fno-finite-math-only -fomit-frame-pointer -fno-signed-zeros -fno-math-errno -funroll-loops -ftree-vectorize")
endif()

# Enable debug flags (use if you want to debug in gdb)
# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g3 -Wall -Wuninitialized -fno-omit-frame-pointer")

# Find our ROS version!
# NOTE: Default to using the ROS1 package if both are in our enviroment
# NOTE: https://github.com/romainreignier/share_ros1_ros2_lib_demo
find_package(catkin QUIET COMPONENTS roscpp)
find_package(ament_cmake QUIET)
if (catkin_FOUND)
    message(STATUS "ROS *1* version found, building ROS1.cmake")
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ROS1.cmake)
elseif (ament_cmake_FOUND)
    message(STATUS "ROS *2* version found, building ROS2.cmake")
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ROS2.cmake)
else ()
    message(STATUS "No ROS versions found, building ROS1.cmake")
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ROS1.cmake)
endif ()



