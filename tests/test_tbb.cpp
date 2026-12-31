////////////////////////////////////////////////////////////////////////////////
#ifdef POLYFEM_WITH_TBB

#include <catch2/catch_test_macros.hpp>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/enumerable_thread_specific.h>
#include <utility>
#include <vector>
////////////////////////////////////////////////////////////////////////////////

TEST_CASE("parallel_for", "[tbb_test]")
{
	std::vector<int> data(100000);

	tbb::parallel_for(size_t(0), data.size(), [&](size_t i) { data[i] -= i; });

	bool all_visited_once = true;
	for (size_t i = 0; i < data.size(); ++i)
		all_visited_once = all_visited_once && data[i] == -int(i);
	CHECK(all_visited_once);
}

TEST_CASE("parallel_for_memory", "[tbb_test]")
{
	typedef tbb::enumerable_thread_specific<std::pair<int, int>> CounterType;
	CounterType counters(std::make_pair(0, 0));

	tbb::parallel_for(tbb::blocked_range<int>(0, 100000000), [&](const tbb::blocked_range<int> &r) {
		CounterType::reference loc_counter = counters.local();
		++loc_counter.first;
		for (int i = r.begin(); i != r.end(); ++i)
			++loc_counter.second;
	});

	int calls = 0, iterations = 0;
	for (const auto &counter : counters)
	{
		calls += counter.first;
		iterations += counter.second;
	}
	CHECK(calls > 0);
	CHECK(iterations == 100000000);
}

#endif
