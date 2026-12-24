#pragma once

#include <string>
#include <string_view>
#include <typeinfo>

namespace RLGC {

	/** The compiler's readable name for a type: MSVC's name() as is, GCC's and Clang's demangled. */
	std::string ReadableTypeName(const std::type_info& type);

	/**
	 * A type's name for saving and for comparing across machines: the same on MSVC, GCC and Clang.
	 * Namespaces and class or struct keywords are dropped, so moving a type to another namespace keeps its name,
	 * and template arguments are reduced the same way ("Wrapper<Inner,3>").
	 */
	std::string StableTypeName(const std::type_info& type);

	/** StableTypeName of a name a compiler produced: MSVC's ("class RLGC::Foo"), GCC's mangled ("N4RLGC3FooE") or a demangled one. */
	std::string StableTypeName(std::string_view compilerName);
}
