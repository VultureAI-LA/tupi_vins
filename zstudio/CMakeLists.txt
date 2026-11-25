cmake_minimum_required(VERSION 3.10)
project(zstudio)

option(ZSTUDIO_STANDALONE "Install the studio without a ROS build system" OFF)
# requirements.txt is resolved at install time: requirements the Python
# interpreter already provides (distribution / rosdep packages) are kept, the
# missing ones are pip-installed into <libdir>/zstudio/python-deps (never
# into the system Python), which zstudio appends to sys.path.
option(ZSTUDIO_INSTALL_PYTHON_DEPS "Install missing Python requirements (requirements.txt) during install" ON)
option(ZSTUDIO_PYTHON_DEPS_STRICT "Fail the install when a Python requirement cannot be installed" OFF)
find_package(Python3 COMPONENTS Interpreter)

# Install-time hook for requirements.txt; <dest> is relative to the install prefix.
function(zstudio_install_requirements dest)
    install(FILES requirements.txt DESTINATION ${dest})
    if (NOT ZSTUDIO_INSTALL_PYTHON_DEPS)
        return()
    endif ()
    if (NOT Python3_EXECUTABLE)
        message(WARNING "zstudio: no Python 3 interpreter found; Python requirements are not installed")
        return()
    endif ()
    set(strict "")
    if (ZSTUDIO_PYTHON_DEPS_STRICT)
        set(strict "--strict")
    endif ()
    install(CODE "
        set(_ov_target \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${dest}/python-deps\")
        execute_process(
            COMMAND \"${Python3_EXECUTABLE}\" \"${CMAKE_CURRENT_SOURCE_DIR}/scripts/install_requirements.py\"
                    --requirements \"${CMAKE_CURRENT_SOURCE_DIR}/requirements.txt\"
                    --target \"\${_ov_target}\" --python \"${Python3_EXECUTABLE}\" ${strict}
            RESULT_VARIABLE _ov_result)
        if (NOT _ov_result EQUAL 0)
            message(FATAL_ERROR \"zstudio: Python requirements could not be installed (see above)\")
        endif ()
    ")
endfunction()
# OpenVINS estimator presets (repository config/) double as VIO config templates.
set(OV_CONFIG_PRESETS "${CMAKE_CURRENT_SOURCE_DIR}/../config" CACHE PATH "Directory of OpenVINS config presets to install for the studio's VIO page")
if (NOT ZSTUDIO_STANDALONE AND (CATKIN_DEVEL_PREFIX OR "$ENV{ROS_VERSION}" STREQUAL "1"))
    find_package(catkin REQUIRED)
    catkin_python_setup()
    catkin_package()
    catkin_install_python(PROGRAMS scripts/zstudio scripts/ov_zcalib_realsense_bridge scripts/ov_log_inspector DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
    install(DIRECTORY launch config DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
    # OpenVINS presets used as VIO config templates (repository config/).
    install(DIRECTORY ${OV_CONFIG_PRESETS}/ DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/openvins_config)
    zstudio_install_requirements(${CATKIN_GLOBAL_LIB_DESTINATION}/${PROJECT_NAME})
elseif (NOT ZSTUDIO_STANDALONE AND "$ENV{ROS_VERSION}" STREQUAL "2")
    find_package(ament_cmake REQUIRED)
    find_package(ament_cmake_python REQUIRED)
    ament_python_install_package(zstudio PACKAGE_DIR src/zstudio)
    install(PROGRAMS scripts/zstudio scripts/ov_zcalib_realsense_bridge scripts/ov_log_inspector DESTINATION lib/${PROJECT_NAME})
    install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
    install(DIRECTORY ${OV_CONFIG_PRESETS}/ DESTINATION share/${PROJECT_NAME}/openvins_config)
    zstudio_install_requirements(lib/${PROJECT_NAME})
    ament_package()
else ()
    # Keep a private module directory beside the executable: no pip, ROS, or
    # system Python installation is needed for a relocatable desktop install.
    include(GNUInstallDirs)
    install(PROGRAMS scripts/zstudio scripts/ov_zcalib_realsense_bridge scripts/ov_log_inspector DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(DIRECTORY config DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME})
    install(DIRECTORY ${OV_CONFIG_PRESETS}/ DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/openvins_config)
    install(DIRECTORY src/zstudio DESTINATION ${CMAKE_INSTALL_LIBDIR}/${PROJECT_NAME}
        PATTERN "__pycache__" EXCLUDE)
    zstudio_install_requirements(${CMAKE_INSTALL_LIBDIR}/${PROJECT_NAME})
endif ()

# ROS-free D455 source: a small root-capable helper that streams the camera to
# zstudio's "D455 (direct)" transport over loopback. Built when librealsense is found.
option(ZSTUDIO_BUILD_D455_BRIDGE "Build zstudio_d455_bridge when librealsense2 is available" ON)
if (ZSTUDIO_BUILD_D455_BRIDGE)
    find_package(realsense2 QUIET)
    if (realsense2_FOUND)
        include(GNUInstallDirs)
        add_executable(zstudio_d455_bridge d455_bridge/zstudio_d455_bridge.cpp)
        target_compile_features(zstudio_d455_bridge PRIVATE cxx_std_14)
        target_link_libraries(zstudio_d455_bridge PRIVATE realsense2::realsense2)
        install(TARGETS zstudio_d455_bridge DESTINATION ${CMAKE_INSTALL_BINDIR})
        message(STATUS "zstudio: building zstudio_d455_bridge (librealsense ${realsense2_VERSION})")
    else ()
        message(STATUS "zstudio: librealsense2 not found, skipping zstudio_d455_bridge")
    endif ()
endif ()

include(CTest)
if (BUILD_TESTING)
    if (NOT Python3_EXECUTABLE)
        message(FATAL_ERROR "zstudio tests need a Python 3 interpreter")
    endif ()
    # Checks the D455 bridge's RGB rectifier against OpenCV (header-only, no librealsense).
    add_executable(zstudio_rectify_tool d455_bridge/tests/rectify_tool.cpp)
    target_compile_features(zstudio_rectify_tool PRIVATE cxx_std_14)
    # The D455 bridge's RGB brightness control law against simulated sensors.
    add_executable(zstudio_brightness_test d455_bridge/tests/brightness_test.cpp)
    target_compile_features(zstudio_brightness_test PRIVATE cxx_std_14)
    add_test(NAME zstudio_d455_brightness COMMAND zstudio_brightness_test)
    # The D455 bridge's gyroscope + accelerometer pairing (interpolate / copy).
    add_executable(zstudio_imu_merge_test d455_bridge/tests/imu_merge_test.cpp)
    target_compile_features(zstudio_imu_merge_test PRIVATE cxx_std_14)
    add_test(NAME zstudio_d455_imu_merge COMMAND zstudio_imu_merge_test)
    # The D455 bridge's send queue: a slow client gets whole frame sets from every stream.
    add_executable(zstudio_outbox_test d455_bridge/tests/outbox_test.cpp)
    target_compile_features(zstudio_outbox_test PRIVATE cxx_std_14)
    add_test(NAME zstudio_d455_outbox COMMAND zstudio_outbox_test)
    add_test(NAME zstudio_contracts COMMAND ${Python3_EXECUTABLE} -m unittest discover
        -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p "test_*.py")
    set_tests_properties(zstudio_contracts PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/src;QT_QPA_PLATFORM=offscreen;ZSTUDIO_RECTIFY_TOOL=$<TARGET_FILE:zstudio_rectify_tool>")
endif ()
