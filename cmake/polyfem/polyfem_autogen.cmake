# With POLYFEM_REGENERATE_AUTOGEN, reruns a generator in src/polyfem/autogen when it is newer than
# the files that it writes there (the remaining arguments; name one file if there are many).
function(polyfem_autogen MAIN_TARGET PYTHON_SCRIPT)
	if(NOT POLYFEM_REGENERATE_AUTOGEN)
		return()
	endif()

	find_package(Python3 COMPONENTS Interpreter REQUIRED)
	execute_process(
		COMMAND ${Python3_EXECUTABLE} -c "import sympy, numpy"
		RESULT_VARIABLE MISSING_LIBS OUTPUT_QUIET ERROR_QUIET)
	if(MISSING_LIBS)
		message(WARNING "Unable to find sympy and/or numpy, ${PYTHON_SCRIPT} not running")
		return()
	endif()

	set(AUTOGEN_DIR "${PROJECT_SOURCE_DIR}/src/polyfem/autogen")
	list(TRANSFORM ARGN PREPEND "${AUTOGEN_DIR}/" OUTPUT_VARIABLE OUTPUTS)
	add_custom_command(
		OUTPUT ${OUTPUTS}
		COMMAND ${Python3_EXECUTABLE} ${AUTOGEN_DIR}/${PYTHON_SCRIPT} ${AUTOGEN_DIR}
		DEPENDS ${AUTOGEN_DIR}/${PYTHON_SCRIPT} ${AUTOGEN_DIR}/pretty_print.py
	)

	get_filename_component(NAME ${PYTHON_SCRIPT} NAME_WE)
	add_custom_target(autogen_${NAME} DEPENDS ${OUTPUTS})
	add_dependencies(${MAIN_TARGET} autogen_${NAME})
endfunction()
