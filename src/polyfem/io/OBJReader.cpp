// Modified version of read_obj from libigl to include reading polyline elements
// as edges.
//
// Copyright (C) 2013 Alec Jacobson <alecjacobson@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla Public License
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at http://mozilla.org/MPL/2.0/.

#include "OBJReader.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>

#include <igl/edges.h>
#include <igl/list_to_matrix.h>

#include <polyfem/utils/Logger.hpp>

namespace polyfem::io
{
	namespace
	{
		/// Numbers up to the first word that is not a number.
		std::vector<double> read_numbers(std::istream &words)
		{
			return {std::istream_iterator<double>(words), std::istream_iterator<double>()};
		}
	} // namespace

	bool OBJReader::read(
		const std::string obj_file_name,
		std::vector<std::vector<double>> &V,
		std::vector<std::vector<double>> &TC,
		std::vector<std::vector<double>> &N,
		std::vector<std::vector<int>> &F,
		std::vector<std::vector<int>> &FTC,
		std::vector<std::vector<int>> &FN,
		std::vector<std::vector<int>> &L)
	{
		// Open file, and check for error
		std::ifstream obj_file(obj_file_name);
		if (!obj_file)
		{
			logger().error("OBJReader::read: {:s} could not be opened!", obj_file_name);
			return false;
		}
		return read(obj_file, V, TC, N, F, FTC, FN, L);
	}

	bool OBJReader::read(
		std::istream &obj_file,
		std::vector<std::vector<double>> &V,
		std::vector<std::vector<double>> &TC,
		std::vector<std::vector<double>> &N,
		std::vector<std::vector<int>> &F,
		std::vector<std::vector<int>> &FTC,
		std::vector<std::vector<int>> &FN,
		std::vector<std::vector<int>> &L)
	{
		// File open was successful so clear outputs
		V.clear();
		TC.clear();
		N.clear();
		F.clear();
		FTC.clear();
		FN.clear();
		L.clear();

		// variables and constants to assist parsing the .obj file
		// Constant strings to compare against
		std::string v("v");
		std::string vn("vn");
		std::string vt("vt");
		std::string f("f");
		std::string l("l");
		std::string tic_tac_toe("#");

		std::string line;
		int line_no = 1;
		while (std::getline(obj_file, line))
		{
			std::istringstream words(line);
			// Read first word containing type
			std::string type;
			if (words >> type)
			{
				if (type == v)
				{
					std::vector<double> vertex = read_numbers(words);
					// A weight or a color can follow the coordinates.
					if (vertex.size() > 3)
						vertex.resize(3);

					// if (vertex.size() < 3) {
					//     logger().error(
					//         "OBJReader::read: vertex on line {:d} should have at "
					//         "least 3 coordinates",
					//         line_no);
					//     return false;
					// }

					V.push_back(vertex);
				}
				else if (type == vn)
				{
					std::vector<double> normal = read_numbers(words);
					if (normal.size() < 3)
					{
						logger().error(
							"OBJReader::read: normal on line {:d} should have 3 "
							"coordinates",
							line_no);
						return false;
					}
					normal.resize(3);
					N.push_back(normal);
				}
				else if (type == vt)
				{
					std::vector<double> tex = read_numbers(words);
					if (tex.size() < 2)
					{
						logger().error(
							"OBJReader::read: texture coords on line {:d} should have "
							"2 or 3 coordinates (has {:d})",
							line_no, tex.size());
						return false;
					}
					if (tex.size() > 3)
						tex.resize(3);
					TC.push_back(tex);
				}
				else if (type == f)
				{
					const auto &shift = [&V](const int i) -> int {
						return i < 0 ? i + V.size() : i - 1;
					};
					const auto &shift_t = [&TC](const int i) -> int {
						return i < 0 ? i + TC.size() : i - 1;
					};
					const auto &shift_n = [&N](const int i) -> int {
						return i < 0 ? i + N.size() : i - 1;
					};
					std::vector<int> f;
					std::vector<int> ftc;
					std::vector<int> fn;
					// Read each "word" after type
					std::string word;
					while (words >> word)
					{
						// Process word
						long int i, it, in;
						if (sscanf(word.c_str(), "%ld/%ld/%ld", &i, &it, &in) == 3)
						{
							f.push_back(shift(i));
							ftc.push_back(shift_t(it));
							fn.push_back(shift_n(in));
						}
						else if (sscanf(word.c_str(), "%ld/%ld", &i, &it) == 2)
						{
							f.push_back(shift(i));
							ftc.push_back(shift_t(it));
						}
						else if (sscanf(word.c_str(), "%ld//%ld", &i, &in) == 2)
						{
							f.push_back(shift(i));
							fn.push_back(shift_n(in));
						}
						else if (sscanf(word.c_str(), "%ld", &i) == 1)
						{
							f.push_back(shift(i));
						}
						else
						{
							logger().error(
								"OBJReader::read: face on line {:d} has invalid "
								"element format",
								line_no);
							return false;
						}
					}
					if ((f.size() > 0 && fn.size() == 0 && ftc.size() == 0)
						|| (f.size() > 0 && fn.size() == f.size()
							&& ftc.size() == 0)
						|| (f.size() > 0 && fn.size() == 0
							&& ftc.size() == f.size())
						|| (f.size() > 0 && fn.size() == f.size()
							&& ftc.size() == f.size()))
					{
						// No matter what add each type to lists so that lists
						// are the correct lengths
						F.push_back(f);
						FTC.push_back(ftc);
						FN.push_back(fn);
					}
					else
					{
						logger().error(
							"OBJReader::read: face on line {:d} has invalid format",
							line_no);
						return false;
					}
				}
				else if (type == l)
				{
					// Read the vertex index of each "v" or "v/vt"
					std::vector<int> polyline;
					std::string word;
					int vertex;
					while (words >> word && sscanf(word.c_str(), "%d", &vertex) == 1)
						polyline.push_back(vertex);

					if (polyline.size() < 2)
					{
						logger().error(
							"OBJReader::read: line element on line {:d} should have "
							"at least 2 vertices",
							line_no);
						return false;
					}

					for (int i = 0; i < polyline.size(); i++)
					{
						polyline[i] = polyline[i] < 0 ? polyline[i] + V.size()
													  : polyline[i] - 1;
					}

					L.push_back(polyline);
				}
				else if (
					type[0] == '#' || type[0] == 'g' || type[0] == 's'
					|| type == "usemtl" || type == "mtllib")
				{
					// ignore comments or other stuff
				}
				else
				{
					// ignore any other lines
					logger().warn(
						"OBJReader::read: ignored non-comment line {:d}: {:s}", line_no, line);
				}
			}
			else
			{
				// ignore empty line
			}
			line_no++;
		}

		assert(F.size() == FN.size());
		assert(F.size() == FTC.size());

		return true;
	}

	bool OBJReader::read(
		const std::string obj_file_name,
		std::vector<std::vector<double>> &V,
		std::vector<std::vector<int>> &F,
		std::vector<std::vector<int>> &L)
	{
		std::vector<std::vector<double>> TC, N;
		std::vector<std::vector<int>> FTC, FN;
		return read(obj_file_name, V, TC, N, F, FTC, FN, L);
	}

	bool OBJReader::read(
		const std::string str,
		Eigen::MatrixXd &V,
		Eigen::MatrixXi &E,
		Eigen::MatrixXi &F)
	{
		std::vector<std::vector<double>> vV, vTC, vN;
		std::vector<std::vector<int>> vF, vFTC, vFN, vL;
		bool success = read(str, vV, vTC, vN, vF, vFTC, vFN, vL);
		if (!success)
		{
			// read(str,vV,vTC,vN,vF,vFTC,vFN) should have already printed
			// an error message
			return false;
		}
		bool V_rect = igl::list_to_matrix(vV, V);
		if (!V_rect)
		{
			// igl::list_to_matrix(vV,V) already printed error message
			return false;
		}
		bool F_rect = igl::list_to_matrix(vF, F);
		if (!F_rect)
		{
			// igl::list_to_matrix(vF,F) already printed error message
			return false;
		}
		std::vector<std::vector<int>> vE;
		for (const std::vector<int> &polyline : vL)
		{
			for (int i = 1; i < polyline.size(); i++)
			{
				vE.push_back({{polyline[i - 1], polyline[i]}});
			}
		}
		bool E_rect = igl::list_to_matrix(vE, E);
		if (!E_rect)
		{
			logger().error("OBJReader::read: edges not rectangular matrix!");
			return false;
		}
		// if (F.size())
		// {
		// 	Eigen::MatrixXi faceE;
		// 	igl::edges(F, faceE);
		// 	E.conservativeResize(E.rows() + faceE.rows(), 2);
		// 	E.bottomRows(faceE.rows()) = faceE;
		// }

		return true;
	}
} // namespace polyfem::io
